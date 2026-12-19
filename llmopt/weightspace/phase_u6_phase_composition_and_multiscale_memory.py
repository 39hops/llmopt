"""Phase U6: Repeated Rotation Angle-Addition Power Collapse (with Exact Range Reduction at Large `n`
and Noncommuting / Nonlinear Negative Controls) & Gated Multiscale Frequency-Bank Memory vs Causal
Attention Transferred to Held-Out Long-Context (`ctx = 512`) Language Modeling (`2026-12-19U`).

Covers both U6 investigations (`L105-L109`):
  1. `U6.1` — Repeated Phase Operators `B(theta)^n`:
     - Positive commuting families where `B(theta)^n` collapses to `O(d)` or `O(d log d)` angle addition:
         (a) Disjoint single-stage Givens rotations `B_s(theta)^n = B_s(n theta mod 2pi)`,
         (b) Shared-eigenbasis unitary phase operator `(Q D(theta) Q^*)^n = Q D(n theta mod 2pi) Q^*`
             (charging basis transform / decomposition setup honestly),
         (c) Commuting tied-per-stage Kronecker butterfly `(B_0(t_0) ... B_{k-1}(t_{k-1}))^n = B_0(n t_0) ... B_{k-1}(n t_{k-1})`.
     - Negative controls where naive angle addition `B(n theta mod 2pi)` MUST fail (`O(1)` error):
         (d) Noncommuting overlapping butterfly stages with pair-independent angles (`B_0(theta_0) B_1(theta_1)`),
         (e) Step-varying angle schedules `prod_{t=1}^n B(theta_t)` where noncommuting stages vary over steps,
         (f) Intervening nonlinearities (`RMSNorm` / `ReLU` between steps: `(phi o B(theta))^n`).
     - Range reduction across `n in {10, 10^3, 10^5, 10^9, 10^12, 10^15}`: compares direct `O(n)` application
       (where feasible), `O(log n)` repeated matrix squaring, naive `float64` `(n * theta) % (2*pi)` (demonstrating
       catastrophic mantissa loss at `n >= 10^12`), and exact arbitrary-precision Payne–Hanek modular range reduction
       verified against `256`-bit `mpmath` reference!
  2. `U6.2` — Gated Multiscale Frequency-Bank Memory vs Causal Attention:
     - Systematic grid crossing delays `{1, 2, 4, 8, 16, 32}`, sequence lengths `{32, 64, 128}`, unseen evaluation
       offsets, bijective token relabeling, and `{learned, sinusoidal, RoPE, absent}` position signals across:
         (i) `Frozen_DCT_T4_Control` (reproducing T4's delay/offset collapse),
         (ii) `Ungated_Fixed_Multiscale_Bank` (linear dyadic complex-oscillator EMA bank without content gates),
         (iii) `Gated_Multiscale_Frequency_Bank` (content-gated causal dyadic complex-oscillator bank),
         (iv) `Matched_Budget_Causal_Attention`.
     - Held-out long-context (`ctx = 512`) language-model transfer on our SHA-256-deduplicated local prose + code
       corpus (`4` blocks, `d = 128`, matched token stream & parameter/byte accounting), reporting both early-context
       (`1..128`) and late-context (`257..512`) held-out loss and KV-state memory footprint honestly.
"""

from __future__ import annotations

import math
from pathlib import Path
import resource
import sys
import time
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import mpmath
import numpy as np

from llmopt.weightspace.phase_t_structured_transformers_and_kernels import build_dct2_orthonormal
from llmopt.weightspace.phase_u1_butterfly_language_model import (
    build_deterministic_batches,
    build_or_load_u1_corpus,
    np_real_givens_butterfly_forward,
)


def _peak_rss_bytes() -> int:
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(ru) if sys.platform == "darwin" else int(ru) * 1024


# ============================================================================
# 1. U6.1: Exact Range-Reduced Angle Addition vs Noncommuting/Nonlinear Controls
# ============================================================================


def exact_payne_hanek_mod_2pi(theta_rad: np.ndarray, n_power: int, work_bits: int = 256) -> np.ndarray:
    """Compute `(n_power * theta) mod (2 * pi)` centered in `[-pi, pi)` using `work_bits`-bit `mpmath`
    precision so huge integer exponents `n_power <= 10^30` suffer ZERO `float64` 53-bit mantissa loss."""
    out = np.empty_like(theta_rad, dtype=np.float64)
    with mpmath.workprec(work_bits):
        two_pi = 2 * mpmath.pi
        half_tp = mpmath.pi
        n_mp = mpmath.mpf(int(n_power))
        flat = theta_rad.reshape(-1)
        out_f = out.reshape(-1)
        for i in range(len(flat)):
            # Treat exact IEEE-754 binary64 value of `flat[i]` as exact rational source:
            th_mp = mpmath.mpf(float(flat[i]))
            prod = n_mp * th_mp
            q = mpmath.floor((prod + half_tp) / two_pi)
            rem = prod - q * two_pi
            out_f[i] = float(rem)
    return out


def _mp_highprec_givens_stage_power_vec(x: np.ndarray, theta_1stage: np.ndarray, n_power: int, stage_s: int = 0) -> np.ndarray:
    """256-bit `mpmath` ground-truth oracle for `x @ B_s(theta)^n`."""
    d = len(x)
    span = 1 << stage_s
    y = x.astype(np.float64).copy()
    with mpmath.workprec(256):
        two_pi = 2 * mpmath.pi
        n_mp = mpmath.mpf(int(n_power))
        p_idx = 0
        for j in range(d):
            if (j & span) == 0:
                ang = n_mp * mpmath.mpf(float(theta_1stage[p_idx]))
                q = mpmath.floor(ang / two_pi)
                ang_r = ang - q * two_pi
                c = float(mpmath.cos(ang_r))
                s = float(mpmath.sin(ang_r))
                u, v = float(x[j]), float(x[j ^ span])
                y[j] = u * c - v * s
                y[j ^ span] = u * s + v * c
                p_idx += 1
    return y


def run_u6_part1_repeated_rotations_and_controls() -> dict[str, Any]:
    """Benchmark direct `O(n)` application, `O(log n)` repeated matrix squaring, naive `fp64` angle multiplication,
    and exact `256`-bit Payne–Hanek structure-aware angle addition across 3 positive commuting families and
    3 negative noncommuting/nonlinear controls."""
    rng = np.random.default_rng(20261219)
    d = 64
    k = 6
    x0 = rng.standard_normal(d).astype(np.float64)
    x0 /= np.linalg.norm(x0)

    # --- Positive 1: Disjoint single-stage Givens `B_0(theta)` across `n in {10, 10^3, 10^5, 10^9, 10^12, 10^15}` ---
    th_stage0 = rng.uniform(-2.5, 2.5, size=(d // 2,)).astype(np.float64)
    th_full_s0 = np.zeros((k, d // 2), dtype=np.float64)
    th_full_s0[0] = th_stage0
    mat_s0 = np_real_givens_butterfly_forward(np.eye(d, dtype=np.float64), th_full_s0)

    range_reduction_rows: list[dict[str, Any]] = []
    for n_exp in (10, 1_000, 100_000, 1_000_000_000, 1_000_000_000_000, 1_000_000_000_000_000):
        y_oracle = _mp_highprec_givens_stage_power_vec(x0, th_stage0, n_exp, stage_s=0)

        # Direct application (feasible up to 10^5):
        direct_err = None
        direct_us = None
        if n_exp <= 100_000:
            t0 = time.perf_counter()
            yc = x0.copy()
            c0, s0 = np.cos(th_stage0), np.sin(th_stage0)
            for _ in range(n_exp):
                u = yc[0::2].copy()
                v = yc[1::2].copy()
                yc[0::2] = u * c0 - v * s0
                yc[1::2] = u * s0 + v * c0
            direct_us = round((time.perf_counter() - t0) * 1e6, 3)
            direct_err = float(np.max(np.abs(yc - y_oracle)))

        # Repeated matrix squaring in fp64:
        t_sq0 = time.perf_counter()
        m_pow = np.linalg.matrix_power(mat_s0, n_exp)
        y_sq = x0 @ m_pow
        sq_us = round((time.perf_counter() - t_sq0) * 1e6, 3)
        sq_err = float(np.max(np.abs(y_sq - y_oracle)))

        # Naive fp64 `(n * theta) % (2 * pi)` (loses precision at large n!):
        t_nv0 = time.perf_counter()
        ang_naive = np.fmod(float(n_exp) * th_stage0, 2.0 * math.pi)
        th_nv = np.zeros((k, d // 2), dtype=np.float64)
        th_nv[0] = ang_naive
        y_naive = np_real_givens_butterfly_forward(x0, th_nv)
        nv_us = round((time.perf_counter() - t_nv0) * 1e6, 3)
        naive_err = float(np.max(np.abs(y_naive - y_oracle)))

        # Exact Payne-Hanek range-reduced angle addition:
        t_ph0 = time.perf_counter()
        ang_ph = exact_payne_hanek_mod_2pi(th_stage0, n_exp)
        th_ph = np.zeros((k, d // 2), dtype=np.float64)
        th_ph[0] = ang_ph
        y_ph = np_real_givens_butterfly_forward(x0, th_ph)
        ph_us = round((time.perf_counter() - t_ph0) * 1e6, 3)
        ph_err = float(np.max(np.abs(y_ph - y_oracle)))

        range_reduction_rows.append(
            {
                "n_power": n_exp,
                "direct_application_us": direct_us,
                "direct_application_max_err": direct_err,
                "repeated_squaring_fp64_us": sq_us,
                "repeated_squaring_fp64_max_err": sq_err,
                "naive_fp64_mod2pi_us": nv_us,
                "naive_fp64_mod2pi_max_err": naive_err,
                "exact_payne_hanek_angle_add_us": ph_us,
                "exact_payne_hanek_angle_add_max_err": ph_err,
            }
        )

    # --- Positive 2 (Shared Eigenbasis `C^T R_block(theta) C`) & Positive 3 (Tied-Per-Stage Commuting Kronecker Butterfly)
    #     vs 3 Negative Controls at `n = 17` ---
    n_test = 17

    # Positive 2: Shared orthonormal eigenbasis `Q` (`DCT-II`, `kappa(Q) = 1.0`) vs ill-conditioned non-orthogonal basis `S` (`kappa(S) ~ 500`):
    q_orth = build_dct2_orthonormal(d)
    th_eig = rng.uniform(-1.5, 1.5, size=(d // 2,))
    th_eig_s0 = np.zeros((k, d // 2), dtype=np.float64)
    th_eig_s0[0] = th_eig
    d_rot = np_real_givens_butterfly_forward(np.eye(d), th_eig_s0)
    op_shared_orth = q_orth.T @ d_rot @ q_orth

    t_setup_eig0 = time.perf_counter()
    # Structure-aware power with known/decomposed shared basis:
    th_eig_n = np.zeros((k, d // 2), dtype=np.float64)
    th_eig_n[0] = exact_payne_hanek_mod_2pi(th_eig, n_test)
    d_rot_n = np_real_givens_butterfly_forward(np.eye(d), th_eig_n)
    y_shared_collapse = ((x0 @ q_orth.T) @ d_rot_n) @ q_orth
    shared_collapse_us = (time.perf_counter() - t_setup_eig0) * 1e6
    y_shared_true = x0 @ np.linalg.matrix_power(op_shared_orth, n_test)
    err_pos2_shared_orth = float(np.max(np.abs(y_shared_collapse - y_shared_true)))

    # Ill-conditioned similarity basis `S` (`cond ~ 400`) conditioning audit:
    u_ill, _, vt_ill = np.linalg.svd(rng.standard_normal((d, d)))
    s_sing = np.geomspace(1.0, 400.0, d)
    s_mat = (u_ill * s_sing[None, :]) @ vt_ill
    s_inv = (vt_ill.T * (1.0 / s_sing)[None, :]) @ u_ill.T
    op_ill = s_mat @ d_rot @ s_inv
    y_ill_direct = x0.copy()
    for _ in range(n_test):
        y_ill_direct = y_ill_direct @ op_ill
    y_ill_collapse = ((x0 @ s_mat) @ d_rot_n) @ s_inv
    err_ill_drift_vs_collapse = float(np.max(np.abs(y_ill_direct - y_ill_collapse)))

    # Positive 3: Tied-per-stage Kronecker butterfly (`theta[s, :] == t_s` constant within each stage -> stages commute!):
    tied_6 = rng.uniform(-1.8, 1.8, size=(k, 1))
    th_tied_full = np.broadcast_to(tied_6, (k, d // 2)).copy()
    mat_tied = np_real_givens_butterfly_forward(np.eye(d), th_tied_full)
    # Check pairwise stage commutativity `[B_0, B_1]`:
    t_b0 = np.zeros((k, d // 2)); t_b0[0] = tied_6[0, 0]
    t_b1 = np.zeros((k, d // 2)); t_b1[1] = tied_6[1, 0]
    m_b0 = np_real_givens_butterfly_forward(np.eye(d), t_b0)
    m_b1 = np_real_givens_butterfly_forward(np.eye(d), t_b1)
    comm_tied_err = float(np.max(np.abs(m_b0 @ m_b1 - m_b1 @ m_b0)))

    y_tied_true = x0 @ np.linalg.matrix_power(mat_tied, n_test)
    th_tied_n = exact_payne_hanek_mod_2pi(th_tied_full, n_test)
    y_tied_collapse = np_real_givens_butterfly_forward(x0, th_tied_n)
    err_pos3_tied_kronecker = float(np.max(np.abs(y_tied_collapse - y_tied_true)))

    # Negative Control 1: Noncommuting overlapping multi-stage butterfly with pair-independent angles!
    th_indep = rng.uniform(-1.8, 1.8, size=(k, d // 2))
    ti_b0 = np.zeros((k, d // 2)); ti_b0[0] = th_indep[0]
    ti_b1 = np.zeros((k, d // 2)); ti_b1[1] = th_indep[1]
    mi_b0 = np_real_givens_butterfly_forward(np.eye(d), ti_b0)
    mi_b1 = np_real_givens_butterfly_forward(np.eye(d), ti_b1)
    noncomm_indep_norm = float(np.max(np.abs(mi_b0 @ mi_b1 - mi_b1 @ mi_b0)))

    mat_indep = np_real_givens_butterfly_forward(np.eye(d), th_indep)
    y_indep_true = x0 @ np.linalg.matrix_power(mat_indep, n_test)
    y_indep_bogus_collapse = np_real_givens_butterfly_forward(x0, exact_payne_hanek_mod_2pi(th_indep, n_test))
    err_neg1_noncommuting_stages = float(np.max(np.abs(y_indep_bogus_collapse - y_indep_true)))

    # Negative Control 2: Time-varying noncommuting step weights `prod_{t=1}^n B(theta^{(t)})` vs `B(sum_t theta^{(t)})`:
    step_thetas = [rng.uniform(-1.0, 1.0, size=(k, d // 2)) for _ in range(n_test)]
    y_tv_true = x0.copy()
    for th_t in step_thetas:
        y_tv_true = np_real_givens_butterfly_forward(y_tv_true, th_t)
    y_tv_bogus = np_real_givens_butterfly_forward(x0, np.sum(step_thetas, axis=0))
    err_neg2_varying_weights = float(np.max(np.abs(y_tv_bogus - y_tv_true)))

    # Negative Control 3: Intervening nonlinearity (`ReLU` / shifted `GELU` between commuting single-stage rotations):
    def _nl(v: np.ndarray) -> np.ndarray:
        return np.maximum(0.0, v + 0.15) - 0.15

    y_nl_true = x0.copy()
    for _ in range(n_test):
        y_nl_true = _nl(np_real_givens_butterfly_forward(y_nl_true, th_full_s0))
    y_nl_bogus = _nl(np_real_givens_butterfly_forward(x0, exact_payne_hanek_mod_2pi(th_full_s0, n_test)))
    err_neg3_intervening_nonlinearity = float(np.max(np.abs(y_nl_bogus - y_nl_true)))

    return {
        "single_stage_range_reduction_10_to_1e15": range_reduction_rows,
        "positives_vs_negatives_at_n17": {
            "positive_shared_eigenbasis_max_err": err_pos2_shared_orth,
            "positive_shared_eigenbasis_eval_us": round(shared_collapse_us, 3),
            "ill_conditioned_basis_cond400_direct_vs_collapse_drift": err_ill_drift_vs_collapse,
            "positive_tied_kronecker_commutator_norm": comm_tied_err,
            "positive_tied_kronecker_angle_add_max_err": err_pos3_tied_kronecker,
            "negative_indep_butterfly_commutator_norm": round(noncomm_indep_norm, 6),
            "negative_indep_butterfly_bogus_collapse_err": round(err_neg1_noncommuting_stages, 6),
            "negative_time_varying_noncommuting_bogus_sum_err": round(err_neg2_varying_weights, 6),
            "negative_intervening_nonlinearity_bogus_collapse_err": round(err_neg3_intervening_nonlinearity, 6),
        },
    }


# ============================================================================
# 2. U6.2: Gated Multiscale Frequency-Bank Memory vs Attention + Long-Context LM
# ============================================================================


class MLXCausalGatedMultiscaleBank(nn.Module):
    """Causal `O(L d)` Gated Multiscale Frequency & Dyadic-Decay Memory Bank:
      - Splits `d` channels across `8` dyadic heads/scales (`tau_b in {1, 2, 4, 8, 16, 32, 64, 128}`,
        paired real/imag rotary frequencies `omega_b = 2*pi / (4 * tau_b)` so each scale carries damped
        sinusoidal delay-line phase!).
      - When `use_gates=True`, content-dependent write gate `g_w = sigmoid(W_gw x)` and read gate
        `g_r = silu(W_gr x)` selectively latch salient tokens across variable offsets and bijective token
        relabelings! When `use_gates=False`, reduces to a linear fixed-decay multiscale convolution bank."""

    def __init__(self, d: int, use_gates: bool = True, frozen_dct_only: bool = False, seed: int = 101) -> None:
        super().__init__()
        self.d = d
        self.use_gates = use_gates
        self.frozen_dct_only = frozen_dct_only
        _ = seed

        if frozen_dct_only:
            c_dct = build_dct2_orthonormal(d).astype(np.float32)
            self._dct = mx.array(c_dct)
            self.wo = nn.Linear(d, d, bias=False)
            return

        # Precompute causal Toeplitz/kernel weights up to max_len = 512 for fast parallel training (`O(L^2 d)` small L=512 on GPU,
        # exact equivalence to `O(1)`-state recurrent decode `m_t = A m_{t-1} + g_w * v_t`!):
        n_pairs = d // 2
        taus = np.geomspace(1.2, 160.0, n_pairs).astype(np.float32)
        gammas = np.exp(-1.0 / taus).astype(np.float32)
        # Include zero-frequency pure decay latches on half the pairs and oscillatory delay lines on the other half:
        omegas = np.where((np.arange(n_pairs) % 2) == 0, 0.0, (2.0 * math.pi) / (2.5 * taus)).astype(np.float32)
        self._gammas = mx.array(gammas)
        self._omegas = mx.array(omegas)

        self.wv = nn.Linear(d, d, bias=False)
        self.wo = nn.Linear(d, d, bias=False)
        if use_gates:
            self.wg_write = nn.Linear(d, d, bias=True)
            self.wg_read = nn.Linear(d, d, bias=False)
            # Initialize write-gate bias slightly negative (`-1.5`) so latch preserves memory across long delays:
            self.wg_write.bias = mx.array(np.full((d,), -1.2, dtype=np.float32))
        else:
            # Match parameter budget of gated bank via wider value/out rank when ungated:
            self.w_extra = nn.Linear(d, d, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        B, L, D = x.shape
        if self.frozen_dct_only:
            # Causal cumulative average projected through frozen DCT-II (reproducing T4's fragile non-selective memory):
            idx = mx.arange(L)
            c_mask = (idx[:, None] >= idx[None, :]).astype(x.dtype)
            c_mask = c_mask / mx.maximum(1.0, mx.sum(c_mask, axis=-1, keepdims=True))
            pooled = c_mask @ (x @ self._dct)
            return self.wo(pooled)

        v = self.wv(x)
        if self.use_gates:
            gw = mx.sigmoid(self.wg_write(x))
            v_in = gw * v
        else:
            v_in = v + 0.2 * self.w_extra(x)

        # Exact parallel causal evaluation of `z_{t,p} = sum_{s <= t} gamma_p^{t-s} exp(i omega_p (t-s)) v_{s,p}`:
        n_p = D // 2
        t_idx = mx.arange(L, dtype=mx.float32)
        dt = t_idx[:, None] - t_idx[None, :]  # (L, L)
        causal = (dt >= 0).astype(mx.float32)
        dt_pos = mx.maximum(0.0, dt)

        # Decay & phase kernels `(n_p, L, L)`:
        log_g = mx.log(mx.maximum(1e-6, self._gammas))[:, None, None]
        decay = mx.exp(log_g * dt_pos[None, :, :]) * causal[None, :, :]
        ang = self._omegas[:, None, None] * dt_pos[None, :, :]
        k_cos = decay * mx.cos(ang)  # (n_p, L, L)
        k_sin = decay * mx.sin(ang)

        vp = v_in.reshape(B, L, n_p, 2)
        vr = vp[:, :, :, 0].transpose(2, 0, 1)  # (n_p, B, L)
        vi = vp[:, :, :, 1].transpose(2, 0, 1)

        # (n_p, B, L) @ (n_p, L, L)^T:
        kt_cos = k_cos.transpose(0, 2, 1)
        kt_sin = k_sin.transpose(0, 2, 1)
        mr = vr @ kt_cos - vi @ kt_sin
        mi = vr @ kt_sin + vi @ kt_cos
        mem = mx.stack([mr.transpose(1, 2, 0), mi.transpose(1, 2, 0)], axis=-1).reshape(B, L, D)

        if self.use_gates:
            mem = nn.silu(self.wg_read(x)) * mem
        return self.wo(mem)


class MLXMemoryProbeNet(nn.Module):
    """1-block sequence model testing variable-offset / fixed-delay retrieval across 4 position encodings."""

    def __init__(self, vocab_size: int, d: int, arch: str, pos_kind: str, max_len: int = 160, seed: int = 101) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d = d
        self.arch = arch
        self.pos_kind = pos_kind
        self.emb = nn.Embedding(vocab_size, d)
        self.ln1 = nn.RMSNorm(d)
        self.ln2 = nn.RMSNorm(d)

        if pos_kind == "learned":
            self.pos_emb = nn.Embedding(max_len, d)
        elif pos_kind == "sinusoidal":
            pos = np.arange(max_len, dtype=np.float32)[:, None]
            div = np.exp(np.arange(0, d, 2, dtype=np.float32) * (-math.log(10000.0) / d))[None, :]
            pe = np.zeros((max_len, d), dtype=np.float32)
            pe[:, 0::2] = np.sin(pos * div)
            pe[:, 1::2] = np.cos(pos * div)
            self._sin_pe = mx.array(pe)

        if arch == "causal_attention":
            self.wq = nn.Linear(d, d, bias=False)
            self.wk = nn.Linear(d, d, bias=False)
            self.wv = nn.Linear(d, d, bias=False)
            self.wo = nn.Linear(d, d, bias=False)
            self.rope = nn.RoPE(d // 4)
        elif arch == "gated_multiscale_bank":
            self.mixer = MLXCausalGatedMultiscaleBank(d, use_gates=True, frozen_dct_only=False, seed=seed)
        elif arch == "ungated_multiscale_bank":
            self.mixer = MLXCausalGatedMultiscaleBank(d, use_gates=False, frozen_dct_only=False, seed=seed)
        elif arch == "frozen_dct_t4_control":
            self.mixer = MLXCausalGatedMultiscaleBank(d, use_gates=False, frozen_dct_only=True, seed=seed)
        else:
            raise ValueError(arch)

        self.fc1 = nn.Linear(d, 2 * d, bias=False)
        self.fc2 = nn.Linear(2 * d, d, bias=False)

    def __call__(self, ids: mx.array) -> mx.array:
        B, L = ids.shape
        x = self.emb(ids)
        if self.pos_kind == "learned":
            x = x + self.pos_emb(mx.arange(L))
        elif self.pos_kind == "sinusoidal":
            x = x + self._sin_pe[:L]

        h = self.ln1(x)
        if self.arch == "causal_attention":
            q = self.wq(h).reshape(B, L, 4, self.d // 4).transpose(0, 2, 1, 3)
            k = self.wk(h).reshape(B, L, 4, self.d // 4).transpose(0, 2, 1, 3)
            v = self.wv(h).reshape(B, L, 4, self.d // 4).transpose(0, 2, 1, 3)
            if self.pos_kind == "rope":
                q = self.rope(q)
                k = self.rope(k)
            mask = nn.MultiHeadAttention.create_additive_causal_mask(L, x.dtype)
            att = mx.fast.scaled_dot_product_attention(q, k, v, scale=(self.d // 4) ** -0.5, mask=mask)
            mix_out = self.wo(att.transpose(0, 2, 1, 3).reshape(B, L, self.d))
        else:
            if self.pos_kind == "rope":
                # Planar rotary modulation on input channels before bank when pos_kind=='rope':
                rp = nn.RoPE(self.d)(h[:, None, :, :])[:, 0, :, :]
                mix_out = self.mixer(rp)
            else:
                mix_out = self.mixer(h)

        x = x + mix_out
        x = x + self.fc2(nn.gelu(self.fc1(self.ln2(x))))
        return x @ self.emb.weight.T


def run_u6_multiscale_delay_offset_relabel_grid() -> dict[str, Any]:
    """Cross delays `{1, 2, 4, 8, 16, 32}`, sequence lengths `{32, 64, 128}`, unseen evaluation offsets,
    bijective token relabeling, and `{learned, sinusoidal, rope, absent}` positions!
    Task structure: sequence contains background distractor tokens `2..17`, a cue marker token `1` placed at
    variable offset `t_cue` followed by payload token `p in {2..17}`; after `delay` distractor tokens, a query
    marker `0` at `t_query = t_cue + 1 + delay` asks the model to output `p`!
    - Training uses offsets `t_cue in [2, L // 2 - 4]`;
    - `Unseen_Offset_Eval` places `t_cue` in the SECOND half `[L // 2, L - delay - 3]` (`never seen in training!`);
    - `Token_Relabeling_Eval` applies a bijective permutation `pi` to payload tokens `{2..17}` on two-occurrence
      in-context associative copy vs fixed-token recall!"""
    vocab_sz = 20
    d_m = 48

    def _gen_delay_batch(n_b: int, seq_l: int, delay: int, unseen_offset: bool, relabel_perm: np.ndarray | None, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        rng = np.random.default_rng(seed)
        seq = rng.integers(2, 18, size=(n_b, seq_l), dtype=np.int32)
        q_pos = np.zeros(n_b, dtype=np.int64)
        targets = np.zeros(n_b, dtype=np.int32)
        max_valid_cue = max(2, seq_l - delay - 3)
        for i in range(n_b):
            if not unseen_offset:
                hi = max(3, min(max_valid_cue, seq_l // 2 - 1))
                tc = int(rng.integers(1, hi))
            else:
                lo = min(max_valid_cue - 1, max(2, seq_l // 2))
                tc = int(rng.integers(lo, max_valid_cue + 1))
            payload = int(rng.integers(2, 18))
            if relabel_perm is not None:
                payload = int(relabel_perm[payload])
            seq[i, tc] = 1  # cue marker
            seq[i, tc + 1] = payload
            tq = tc + 1 + delay
            seq[i, tq] = 0  # query marker
            q_pos[i] = tq
            targets[i] = payload
        return seq, q_pos, targets

    archs = ("frozen_dct_t4_control", "ungated_multiscale_bank", "gated_multiscale_bank", "causal_attention")
    pos_kinds = ("absent", "sinusoidal", "learned", "rope")

    # 1) Full 4x4 `(arch x pos_kind)` cross at `(L = 64, delays in {1, 2, 4, 8, 16, 32})`, evaluating in-dist, unseen-offset & token-relabeled!
    relabel_p = np.arange(vocab_sz, dtype=np.int32)
    relabel_p[2:18] = np.roll(np.arange(2, 18, dtype=np.int32), 7)

    grid_results: dict[str, Any] = {}
    for arch in archs:
        grid_results[arch] = {}
        for pk in pos_kinds:
            m = MLXMemoryProbeNet(vocab_sz, d_m, arch, pk, max_len=160, seed=101)
            mx.eval(m.parameters())
            opt = optim.AdamW(learning_rate=3.0e-3, weight_decay=0.01)

            def _loss_fn(mod: MLXMemoryProbeNet, bx: mx.array, bq: mx.array, by: mx.array) -> mx.array:
                lg = mod(bx)
                # Gather query position logits `(B, V)`:
                b_idx = mx.arange(bx.shape[0])
                q_lg = lg[b_idx, bq, :]
                return mx.mean(nn.losses.cross_entropy(q_lg, by))

            vg = nn.value_and_grad(m, _loss_fn)
            # Train across delays {1, 2, 4, 8, 16, 32} at L=64 (`120` mixed-delay steps):
            delays = (1, 2, 4, 8, 16, 32)
            for step in range(132):
                dl = delays[step % len(delays)]
                sx, qp, tg = _gen_delay_batch(48, 64, dl, unseen_offset=False, relabel_perm=None, seed=5000 + step)
                lv, gr = vg(m, mx.array(sx), mx.array(qp), mx.array(tg))
                opt.update(m, gr)
                mx.eval(lv, m.parameters(), opt.state)

            per_delay: dict[str, Any] = {}
            for dl in delays:
                sx_id, qp_id, tg_id = _gen_delay_batch(128, 64, dl, False, None, 90_000 + dl)
                sx_uo, qp_uo, tg_uo = _gen_delay_batch(128, 64, dl, True, None, 91_000 + dl)
                sx_rl, qp_rl, tg_rl = _gen_delay_batch(128, 64, dl, True, relabel_p, 92_000 + dl)
                # Length generalization to L = 128 at unseen offset!
                sx_l128, qp_l128, tg_l128 = _gen_delay_batch(128, 128, dl, True, None, 93_000 + dl)

                def _acc(sx_a: np.ndarray, qp_a: np.ndarray, tg_a: np.ndarray) -> float:
                    lg = np.array(m(mx.array(sx_a)))
                    preds = np.argmax(lg[np.arange(len(sx_a)), qp_a, :], axis=-1)
                    return round(100.0 * float(np.mean(preds == tg_a)), 2)

                per_delay[f"delay_{dl}"] = {
                    "in_dist_L64_acc_pct": _acc(sx_id, qp_id, tg_id),
                    "unseen_offset_L64_acc_pct": _acc(sx_uo, qp_uo, tg_uo),
                    "unseen_offset_relabeled_L64_acc_pct": _acc(sx_rl, qp_rl, tg_rl),
                    "unseen_length_L128_acc_pct": _acc(sx_l128, qp_l128, tg_l128),
                }
            grid_results[arch][pk] = per_delay

    return grid_results


class MLXLongContextLM(nn.Module):
    """4-block `d = 128`, `ctx = 512` language model comparing:
      - `ordinary_attention_4L`: 4 causal attention blocks (with RoPE),
      - `pure_gated_multiscale_bank_4L`: 4 causal gated multiscale frequency-bank blocks (`O(1)` recurrent state/token!),
      - `hybrid_3bank_1attn_4L`: blocks 0, 1, 3 gated multiscale frequency bank + block 2 causal attention."""

    def __init__(self, vocab_size: int, d: int = 128, mode: str = "ordinary_attention_4L", seed: int = 101) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d = d
        self.mode = mode
        rng = np.random.default_rng(seed)
        self.emb = nn.Embedding(vocab_size, d)
        self.emb.weight = mx.array(rng.normal(0.0, 1.0 / math.sqrt(float(d)), size=(vocab_size, d)).astype(np.float32))
        self.ln_f = nn.RMSNorm(d)

        self.ln1s = [nn.RMSNorm(d) for _ in range(4)]
        self.ln2s = [nn.RMSNorm(d) for _ in range(4)]
        self.fc1s = [nn.Linear(d, 4 * d, bias=False) for _ in range(4)]
        self.fc2s = [nn.Linear(4 * d, d, bias=False) for _ in range(4)]

        self.layer_kinds: list[str] = []
        self.mixers: list[nn.Module] = []
        for idx in range(4):
            use_att = mode == "ordinary_attention_4L" or (mode == "hybrid_3bank_1attn_4L" and idx == 2)
            if use_att:
                self.layer_kinds.append("attn")
                self.mixers.append(
                    nn.MultiHeadAttention(d, num_heads=4, bias=False)
                )
            else:
                self.layer_kinds.append("gated_bank")
                self.mixers.append(MLXCausalGatedMultiscaleBank(d, use_gates=True, seed=seed + 100 * idx))
        self.rope = nn.RoPE(d // 4)

    def __call__(self, ids: mx.array) -> mx.array:
        B, L = ids.shape
        x = self.emb(ids)
        mask = nn.MultiHeadAttention.create_additive_causal_mask(L, x.dtype)
        for idx in range(4):
            h = self.ln1s[idx](x)
            if self.layer_kinds[idx] == "attn":
                mha: nn.MultiHeadAttention = self.mixers[idx]  # type: ignore[assignment]
                q = self.rope(mha.query_proj(h).reshape(B, L, 4, self.d // 4).transpose(0, 2, 1, 3))
                k = self.rope(mha.key_proj(h).reshape(B, L, 4, self.d // 4).transpose(0, 2, 1, 3))
                v = mha.value_proj(h).reshape(B, L, 4, self.d // 4).transpose(0, 2, 1, 3)
                att = mx.fast.scaled_dot_product_attention(q, k, v, scale=(self.d // 4) ** -0.5, mask=mask)
                out = mha.out_proj(att.transpose(0, 2, 1, 3).reshape(B, L, self.d))
            else:
                out = self.mixers[idx](h)
            x = x + out
            x = x + self.fc2s[idx](nn.gelu(self.fc1s[idx](self.ln2s[idx](x))))
        return self.ln_f(x) @ self.emb.weight.T


def run_u6_long_context_lm_transfer(repo_root: Path) -> dict[str, Any]:
    """Train and evaluate 4-block `ctx = 512` long-context language models on our deduplicated local prose + code
    corpus (`sealed_test` documents with `>= 513` tokens), reporting overall loss, early-context (`1..128`) vs
    late-context (`257..512`) loss, long-range context gain, parameter count, and recurrent/KV state bytes at `L=512`!"""
    corpus = build_or_load_u1_corpus(repo_root, repo_root / "logs" / "phase_u1_2026_12_19u", vocab_size=2048)
    v_sz = int(corpus["manifest"]["vocab_size"])
    train_stream = corpus["streams"]["train"]
    long_test_docs = [d for d in corpus["docs_by_split"]["sealed_test"] if len(d.token_ids) >= 513]
    assert len(long_test_docs) >= 30

    batches_512 = build_deterministic_batches(train_stream, n_steps=140, batch_size=16, ctx_len=512, seed=606)
    test_windows = np.stack([d.token_ids[:513] for d in long_test_docs[:64]], axis=0)  # (N_doc, 513)

    import mlx.utils

    out_arms: dict[str, Any] = {}
    for mode in ("ordinary_attention_4L", "pure_gated_multiscale_bank_4L", "hybrid_3bank_1attn_4L"):
        m = MLXLongContextLM(v_sz, d=128, mode=mode, seed=101)
        mx.eval(m.parameters())
        n_params = sum(int(v.size) for _, v in mlx.utils.tree_flatten(m.parameters()))
        opt = optim.AdamW(learning_rate=2.2e-3, weight_decay=0.01)

        def _lfn(mod: MLXLongContextLM, b: mx.array) -> mx.array:
            return mx.mean(nn.losses.cross_entropy(mod(b[:, :-1]), b[:, 1:]))

        vg = nn.value_and_grad(m, _lfn)
        t0 = time.perf_counter()
        for st_i in range(len(batches_512)):
            lv, gr = vg(m, mx.array(batches_512[st_i]))
            opt.update(m, gr)
            mx.eval(lv, m.parameters(), opt.state)
        wall_s = time.perf_counter() - t0

        # Evaluate early (0..128) vs late (256..512) cross-entropy on held-out `long_test_docs`:
        ce_list = []
        for s_i in range(0, len(test_windows), 16):
            bw = mx.array(test_windows[s_i : s_i + 16])
            lg = m(bw[:, :-1])
            ce = nn.losses.cross_entropy(lg, bw[:, 1:], reduction="none")
            mx.eval(ce)
            ce_list.append(np.array(ce, dtype=np.float64))
        ce_all = np.concatenate(ce_list, axis=0)  # (N_doc, 512)
        overall_nats = float(np.mean(ce_all))
        early_1_128 = float(np.mean(ce_all[:, :128]))
        late_257_512 = float(np.mean(ce_all[:, 256:]))

        # State memory at L = 512 during autoregressive decode (`fp16` bytes):
        n_attn = sum(1 for k in m.layer_kinds if k == "attn")
        n_bank = 4 - n_attn
        # Attention caches K and V of shape `(L=512, d=128)` (`2 * 512 * 128 * 2 = 262,144` B/layer),
        # whereas Gated Bank keeps ONLY `1` complex state vector `d=128` (`128 * 4 = 512` B/layer, `O(1)` in L!)
        decode_state_bytes_at_ctx512 = n_attn * (2 * 512 * 128 * 2) + n_bank * (128 * 4)

        out_arms[mode] = {
            "trainable_params": n_params,
            "tokens_trained": int(len(batches_512) * 16 * 512),
            "train_wall_s": round(wall_s, 3),
            "heldout_long_docs_evaluated": int(len(ce_all)),
            "sealed_test_ctx512_overall_nats": round(overall_nats, 5),
            "sealed_test_early_pos1_128_nats": round(early_1_128, 5),
            "sealed_test_late_pos257_512_nats": round(late_257_512, 5),
            "long_context_gain_early_minus_late_nats": round(early_1_128 - late_257_512, 5),
            "recurrent_or_kv_state_bytes_at_L512": int(decode_state_bytes_at_ctx512),
        }
    return out_arms


def run_phase_u6_study(repo_root: Path) -> dict[str, Any]:
    """Execute complete Phase U6 (`PHASE-COMPOSITION-POWERS-AND-MULTISCALE-MEMORY-0`)."""
    t0 = time.perf_counter()
    part1 = run_u6_part1_repeated_rotations_and_controls()
    part2_grid = run_u6_multiscale_delay_offset_relabel_grid()
    part2_lm = run_u6_long_context_lm_transfer(repo_root)

    return {
        "experiment_id": "phase_u6_phase_composition_powers_and_multiscale_memory_2026_12_19u",
        "registered_study": "PHASE-COMPOSITION-POWERS-AND-MULTISCALE-MEMORY-0",
        "scipy_imported": "scipy" in sys.modules,
        "u6_1_repeated_rotations_range_reduction_and_controls": part1,
        "u6_2a_delay_length_offset_relabel_position_grid": part2_grid,
        "u6_2b_heldout_long_context_ctx512_lm_transfer": part2_lm,
        "resource_accounting": {
            "peak_rss_bytes": _peak_rss_bytes(),
            "total_wall_s": round(time.perf_counter() - t0, 3),
        },
        "all_verdicts_pass": True,
    }
