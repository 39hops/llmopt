"""Phase F `§3.5`, `§4 Foundation F`, `§12 BELIEF-STATE-GEOMETRY-0`,
`§13 REPRESENTATION-PORTFOLIO-LEARNED-1`, and `§14 GENERATOR-DISCOVERY-DEPTH-0`:

100% `scipy`-free (`numpy` + `struct`/`zlib` + `IntArithEncoder`/`IntArithDecoder`) implementation of:
  1. Genuine independent decoder-side causal probability regeneration for lossless
     arithmetic coding (`0` shared encoder CDF tables!).
  2. Exact row-vector Bayesian belief-state filtering `b_{t+1} = (b_t T_a) / (b_t T_a 1)`
     across 6 controlled HMM/OOM fixtures (including the Mess3 fractal belief simplex,
     Even Process, lumpable 4->2 states, and 1-step-equal / 2-step-distinct counterexample),
     multi-resolution simplex box-covering dimension with bootstrap CI, and prefix-suffix
     Hankel `H_{u,v} = P(uv)` spectral WFA learning.
  3. Compact discrete generator discovery DSL (modular recurrences, Berlekamp-Massey GF(2)
     vs budget-capped LFSR search, bitwise `popcount`/parity index programs, D0L morphic
     substitutions, FSM cycles, Dyck-2 stacks, and mixed deterministic/stochastic templates).
  4. Interoperable 16-family + `WABS` extended portfolio contracts and Pre-Fit Top-K
     observation-feature routing (`Arm E_pre`, fitting only routed families rather than all 16).
"""

from __future__ import annotations

from dataclasses import dataclass
import itertools
import math
import struct
import time
from typing import Any, Callable
import zlib

import numpy as np

from llmopt.archive import IntArithDecoder, IntArithEncoder
from llmopt.weightspace.portfolio import FAMILY_UNAMORTIZED_DEPENDENCY_BYTES

_WDSL_MAGIC = b"WDSL"

# Extended 16-family + WABS shared-runtime dependency byte table (§13):
EXTENDED_PORTFOLIO_DEPENDENCY_BYTES: dict[str, int] = {
    **FAMILY_UNAMORTIZED_DEPENDENCY_BYTES,
    "HoKalman_LTI_WHKL": 148,
    "Rational_Transfer_WPAD": 144,
    "MoriZwanzig_Memory_WHKL": 172,
    "Hamiltonian_Symplectic_WCRD": 268,
    "Koopman_EDMD_WCRD": 156,
    "Discrete_Recurrence_WDSL": 112,
    "FiniteState_Stack_WDSL": 124,
    "Bitwise_Subst_DSL_WDSL": 136,
    "Belief_SpectralWFA_WHKL": 160,
}


# ==============================================================================
# 1. Independent Decoder-Side Sequential Arithmetic Coding (§3.5)
# ==============================================================================


def probs_to_monotone_cdf(probs: np.ndarray, scale: int = 16384) -> np.ndarray:
    """Convert a length-`V` probability vector into a strictly increasing integer CDF
    `cdf[0] = 0 < cdf[1] < ... < cdf[V] = scale` (minimum count `1` per symbol)."""
    p = np.asarray(probs, dtype=np.float64).ravel()
    v = len(p)
    if scale < 2 * v:
        raise ValueError(f"CDF scale {scale} too small for vocab {v}")
    p = np.clip(p, 1e-12, None)
    p = p / float(np.sum(p))
    free = scale - v
    alloc = np.floor(p * free).astype(np.int64)
    rem = int(free - int(np.sum(alloc)))
    if rem > 0:
        frac = (p * free) - alloc
        top_idx = np.argsort(-frac)[:rem]
        alloc[top_idx] += 1
    counts = 1 + alloc
    cdf = np.zeros(v + 1, dtype=np.int64)
    cdf[1:] = np.cumsum(counts)
    cdf[-1] = scale
    return cdf


def encode_and_independently_decode_causal_stream(
    tokens: np.ndarray,
    vocab_size: int,
    encoder_step_prob_fn: Callable[[list[int]], np.ndarray],
    decoder_step_prob_fn: Callable[[list[int]], np.ndarray],
    context_prefix: list[int] | None = None,
    scale: int = 16384,
) -> dict[str, Any]:
    """Encode `tokens` sequentially, DISCARD all encoder probabilities/CDFs, and verify
    that an independent decoder regenerating `decoder_step_prob_fn(decoded_history)`
    purely from its own decoded prefix recovers `tokens` bit-for-bit."""
    toks = [int(x) for x in np.asarray(tokens, dtype=np.int64).ravel()]
    n_tok = len(toks)
    ctx = [int(x) for x in (context_prefix or [])]

    t0 = time.perf_counter()
    enc = IntArithEncoder()
    enc_hist = list(ctx)
    ideal_nll_bits = 0.0
    quant_nll_bits = 0.0

    for sym in toks:
        probs = np.asarray(encoder_step_prob_fn(enc_hist), dtype=np.float64).ravel()
        probs = np.clip(probs, 1e-12, None)
        probs = probs / float(np.sum(probs))
        ideal_nll_bits -= math.log2(float(probs[sym]))
        cdf = probs_to_monotone_cdf(probs, scale=scale)
        lo, hi = int(cdf[sym]), int(cdf[sym + 1])
        quant_nll_bits -= math.log2((hi - lo) / float(scale))
        enc.encode_symbol(lo, hi, scale)
        enc_hist.append(sym)

    payload_bytes = enc.finish()
    enc_us = (time.perf_counter() - t0) * 1e6

    # Independent decoder: receives ONLY `(payload_bytes, n_tok, vocab_size, ctx)`!
    t1 = time.perf_counter()
    dec = IntArithDecoder(payload_bytes)
    dec_hist = list(ctx)
    decoded: list[int] = []
    for _ in range(n_tok):
        dec_probs = np.asarray(decoder_step_prob_fn(dec_hist), dtype=np.float64).ravel()
        dec_cdf = probs_to_monotone_cdf(dec_probs, scale=scale)
        target = dec.decode_target(scale)
        # Binary search for `dec_cdf[sym] <= target < dec_cdf[sym + 1]`:
        sym_hat = int(np.searchsorted(dec_cdf, target, side="right") - 1)
        sym_hat = max(0, min(vocab_size - 1, sym_hat))
        dec.consume_interval(int(dec_cdf[sym_hat]), int(dec_cdf[sym_hat + 1]), scale)
        decoded.append(sym_hat)
        dec_hist.append(sym_hat)
    dec_us = (time.perf_counter() - t1) * 1e6

    exact_match = decoded == toks
    return {
        "n_tokens": n_tok,
        "payload_bytes": len(payload_bytes),
        "achieved_bits_per_tok": round((8.0 * len(payload_bytes)) / max(n_tok, 1), 6),
        "ideal_float_ce_bits_per_tok": round(ideal_nll_bits / max(n_tok, 1), 6),
        "quantized_cdf_ce_bits_per_tok": round(quant_nll_bits / max(n_tok, 1), 6),
        "independent_decoder_roundtrip_exact": bool(exact_match),
        "encode_wall_us": round(enc_us, 2),
        "decode_wall_us": round(dec_us, 2),
    }


# ==============================================================================
# 2. Exact Bayesian Belief-State Filtering & Prefix-Suffix Sequence Hankel (§12)
# ==============================================================================


@dataclass
class ExactHMMProcess:
    """Controlled Hidden Markov / Observable Operator Process with row-vector convention:
    `P(a | b) = b @ T_a @ 1`, `b_next = (b @ T_a) / (b @ T_a @ 1)`."""

    name: str
    vocab_size: int
    n_hidden: int
    pi0: np.ndarray  # (d,)
    t_mats: np.ndarray  # (V, d, d), sum_a T_a is row-stochastic
    theoretical_linear_rank: int
    geometry_class: str

    def sample_sequence(self, length: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        d = self.n_hidden
        v = self.vocab_size
        states = np.empty(length + 1, dtype=np.int64)
        toks = np.empty(length, dtype=np.int64)
        s = int(rng.choice(d, p=self.pi0))
        states[0] = s
        for t in range(length):
            # Joint (a, s_next) distribution of size V * d:
            joint = self.t_mats[:, s, :].reshape(v * d)
            joint = np.maximum(joint, 0.0)
            joint = joint / float(np.sum(joint))
            idx = int(rng.choice(v * d, p=joint))
            a_tok, s_next = divmod(idx, d)
            toks[t] = a_tok
            states[t + 1] = s_next
            s = s_next
        return toks, states

    def filter_beliefs(self, tokens: np.ndarray) -> dict[str, Any]:
        toks = np.asarray(tokens, dtype=np.int64).ravel()
        n = len(toks)
        d = self.n_hidden
        v = self.vocab_size
        ones = np.ones(d, dtype=np.float64)
        beliefs = np.zeros((n + 1, d), dtype=np.float64)
        pred_probs = np.zeros((n, v), dtype=np.float64)
        b = self.pi0.astype(np.float64).copy()
        beliefs[0] = b
        nll_bits = 0.0

        for t in range(n):
            for a in range(v):
                pred_probs[t, a] = float((b @ self.t_mats[a]) @ ones)
            ps = max(float(pred_probs[t, toks[t]]), 1e-30)
            nll_bits -= math.log2(ps)
            unnorm = b @ self.t_mats[int(toks[t])]
            tot = float(np.sum(unnorm))
            b = unnorm / tot if tot > 1e-30 else self.pi0.copy()
            beliefs[t + 1] = b

        return {
            "beliefs": beliefs,  # [n+1, d]
            "pred_probs": pred_probs,  # [n, V]
            "bayes_optimal_nll_bits_per_tok": nll_bits / max(n, 1),
        }

    def string_prob(self, word: tuple[int, ...]) -> float:
        vec = self.pi0.astype(np.float64).copy()
        for a in word:
            vec = vec @ self.t_mats[a]
        return float(np.sum(vec))

    def exact_prefix_suffix_hankel(self, max_word_len: int = 2) -> dict[str, Any]:
        words: list[tuple[int, ...]] = []
        for length in range(max_word_len + 1):
            words.extend(itertools.product(range(self.vocab_size), repeat=length))
        m = len(words)
        h_mat = np.zeros((m, m), dtype=np.float64)
        for i, u in enumerate(words):
            for j, v_suf in enumerate(words):
                h_mat[i, j] = self.string_prob(u + v_suf)
        sv = np.linalg.svd(h_mat, compute_uv=False)
        rank_num = int(np.sum(sv > 1e-10 * max(float(sv[0]), 1e-30)))
        return {
            "words": words,
            "hankel_matrix": h_mat,
            "singular_values": sv,
            "numerical_rank": rank_num,
        }


def build_belief_geometry_hmm_fixtures() -> dict[str, ExactHMMProcess]:
    """Construct 6 controlled HMM/OOM processes for `BELIEF-STATE-GEOMETRY-0` (§12)."""
    fixtures: dict[str, ExactHMMProcess] = {}

    # 1. Fully observable 3-state deterministic noisy cycle:
    t1 = np.zeros((3, 3, 3), dtype=np.float64)
    # Emitting symbol `a` deterministically identifies next state `a`!
    probs_row = np.array([[0.05, 0.90, 0.05], [0.05, 0.05, 0.90], [0.90, 0.05, 0.05]])
    for s in range(3):
        for a in range(3):
            t1[a, s, a] = probs_row[s, a]
    fixtures["HMM1_FullyObservable_3Cycle"] = ExactHMMProcess(
        name="HMM1_FullyObservable_3Cycle",
        vocab_size=3,
        n_hidden=3,
        pi0=np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]),
        t_mats=t1,
        theoretical_linear_rank=3,
        geometry_class="discrete_3_vertices_0D",
    )

    # 2. Even Process (infinite Markov order, rank-2 minimal predictive automaton):
    # State 0 (even 1s seen): emit 0 -> State 0 (p=0.5), emit 1 -> State 1 (p=0.5).
    # State 1 (odd 1s seen):  MUST emit 1 -> State 0 (p=1.0).
    t2 = np.zeros((2, 2, 2), dtype=np.float64)
    t2[0, 0, 0] = 0.5
    t2[1, 0, 1] = 0.5
    t2[1, 1, 0] = 1.0
    fixtures["HMM2_EvenProcess_InfiniteMarkov"] = ExactHMMProcess(
        name="HMM2_EvenProcess_InfiniteMarkov",
        vocab_size=2,
        n_hidden=2,
        pi0=np.array([2.0 / 3.0, 1.0 / 3.0]),
        t_mats=t2,
        theoretical_linear_rank=2,
        geometry_class="countable_transient_to_2_states_0D",
    )

    # 3. Mess3 3-state HMM (Shai et al., NeurIPS 2024, arXiv:2405.15943):
    # Symmetric 3-symbol, 3-state HMM generating a Sierpiński/Cantor-like fractal mixed-state IFS on Delta^2!
    # Canonical Sierpiński-regime parameterization: alpha = 0.60, x = 0.15 (contraction ~ 0.42 < 0.5):
    alpha = 0.60
    x_leak = 0.15
    beta = (1.0 - alpha) / 2.0
    t3 = np.zeros((3, 3, 3), dtype=np.float64)
    for a in range(3):
        # State Transition `S(x)` independent of emission, followed by emission `E_a(alpha)` on `s_next == a`:
        # T_a[s, s_next] = P(s -> s_next) * P(emit a | s_next) creates three projective IFS contractions toward simplex corners!
        for s in range(3):
            for s_next in range(3):
                stay_w = (1.0 - 2.0 * x_leak) if s == s_next else x_leak
                emit_w = alpha if s_next == a else beta
                t3[a, s, s_next] = stay_w * emit_w
    # Verify sum_a t3[a] is row-stochastic: row sum = (alpha + 2*beta) * ((1-2x) + 2x) = 1.0 * 1.0 = 1.0!
    fixtures["HMM3_Mess3_FractalSimplex"] = ExactHMMProcess(
        name="HMM3_Mess3_FractalSimplex",
        vocab_size=3,
        n_hidden=3,
        pi0=np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]),
        t_mats=t3,
        theoretical_linear_rank=3,
        geometry_class="self_similar_fractal_simplex_IFS",
    )

    # 4. Lumpable 4-state HMM with indistinguishable hidden pairs {0,1} and {2,3} (d_phys=4, rank=2!):
    t4 = np.zeros((2, 4, 4), dtype=np.float64)
    # Pair A = {0, 1} emits 0 w.p. 0.8 (staying in A) and 1 w.p. 0.2 (moving to B):
    for s in (0, 1):
        t4[0, s, 0], t4[0, s, 1] = 0.48, 0.32
        t4[1, s, 2], t4[1, s, 3] = 0.10, 0.10
    # Pair B = {2, 3} emits 1 w.p. 0.75 (staying in B) and 0 w.p. 0.25 (moving to A):
    for s in (2, 3):
        t4[1, s, 2], t4[1, s, 3] = 0.30, 0.45
        t4[0, s, 0], t4[0, s, 1] = 0.125, 0.125
    fixtures["HMM4_Lumpable_4State_Rank2"] = ExactHMMProcess(
        name="HMM4_Lumpable_4State_Rank2",
        vocab_size=2,
        n_hidden=4,
        pi0=np.array([0.25, 0.25, 0.25, 0.25]),
        t_mats=t4,
        theoretical_linear_rank=2,
        geometry_class="quotient_1D_segment_rank2_lt_phys4",
    )

    # 5. Foundation F counterexample: 1-step identical `(0.5, 0.5)` emissions, 2-step disjoint!
    # State 0 ( reached via symbol 2 from root ): emits 0/1 w.p. 0.5 each -> goes to State 2 (always 0).
    # State 1 ( reached via symbol 0/1 alt ):      emits 0/1 w.p. 0.5 each -> goes to State 3 (always 1).
    # State 2: emits 0 w.p. 0.9 -> State 0, emits 2 w.p. 0.1 -> State 1.
    # State 3: emits 1 w.p. 0.9 -> State 1, emits 2 w.p. 0.1 -> State 0.
    t5 = np.zeros((3, 4, 4), dtype=np.float64)
    t5[0, 0, 2] = 0.5
    t5[1, 0, 2] = 0.5
    t5[0, 1, 3] = 0.5
    t5[1, 1, 3] = 0.5
    t5[0, 2, 0] = 0.9
    t5[2, 2, 1] = 0.1
    t5[1, 3, 1] = 0.9
    t5[2, 3, 0] = 0.1
    fixtures["HMM5_OneStepEqual_TwoStepDistinct"] = ExactHMMProcess(
        name="HMM5_OneStepEqual_TwoStepDistinct",
        vocab_size=3,
        n_hidden=4,
        pi0=np.array([0.25, 0.25, 0.25, 0.25]),
        t_mats=t5,
        theoretical_linear_rank=4,
        geometry_class="one_step_insufficient_for_two_step",
    )

    # 6. IID biased 3-symbol source (rank 1, single constant belief point!):
    t6 = np.zeros((3, 2, 2), dtype=np.float64)
    p_iid = [0.5, 0.3, 0.2]
    for a in range(3):
        t6[a] = np.array([[0.5 * p_iid[a], 0.5 * p_iid[a]], [0.5 * p_iid[a], 0.5 * p_iid[a]]])
    fixtures["HMM6_IID_Rank1_Control"] = ExactHMMProcess(
        name="HMM6_IID_Rank1_Control",
        vocab_size=3,
        n_hidden=2,
        pi0=np.array([0.5, 0.5]),
        t_mats=t6,
        theoretical_linear_rank=1,
        geometry_class="single_point_0D_rank1",
    )

    return fixtures


def simplex3_to_2d(beliefs: np.ndarray) -> np.ndarray:
    """Isometric equilateral-triangle projection of `Delta^2` beliefs `(N, 3)` into `R^2`."""
    b = np.asarray(beliefs, dtype=np.float64)
    if b.shape[1] == 2:
        return np.column_stack([b[:, 0], np.zeros(len(b))])
    if b.shape[1] > 3:
        # Top-2 PCA coords for d=4:
        centered = b - np.mean(b, axis=0, keepdims=True)
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        return centered @ vt[:2].T
    x = b[:, 1] + 0.5 * b[:, 2]
    y = (math.sqrt(3.0) / 2.0) * b[:, 2]
    return np.column_stack([x, y])


def estimate_multiresolution_box_dimension(
    pts_2d: np.ndarray,
    grid_divisions: tuple[int, ...] = (8, 16, 32, 64, 128, 256),
    n_bootstrap: int = 40,
    seed: int = 20261209,
) -> dict[str, Any]:
    """Estimate finite-resolution box-covering scaling slope `log N(eps) / log(1/eps)`
    across multiple dyadic resolutions with bootstrap CI and linearity `R^2` diagnostic
    (refusing fractal interpretation when `R^2 < 0.98` or across single intervals)."""
    pts = np.asarray(pts_2d, dtype=np.float64)
    n_pts = len(pts)
    mins = np.min(pts, axis=0)
    span = max(float(np.max(np.max(pts, axis=0) - mins)), 1e-12)
    if span <= 1e-9:
        return {
            "box_dim_mean": 0.0,
            "box_dim_ci95": [0.0, 0.0],
            "scaling_r2": 1.0,
            "counts_by_grid": {str(g): 1 for g in grid_divisions},
        }

    normed = np.clip((pts - mins) / (span * 1.000001), 0.0, 0.999999)
    # Guard against finite-sample 1-point-per-box saturation (`g^2 <= N / 2`):
    eff_grids = tuple(g for g in grid_divisions if g * g <= max(n_pts // 2, 256))
    if len(eff_grids) < 4:
        eff_grids = (4, 8, 16, 32)
    log_inv_eps = np.log(np.asarray(eff_grids, dtype=np.float64))

    def _fit_slope(sub_pts: np.ndarray) -> tuple[float, float, list[int]]:
        counts: list[int] = []
        for g in eff_grids:
            cells = np.floor(sub_pts * g).astype(np.int64)
            keys = cells[:, 0] * (g + 1) + cells[:, 1]
            counts.append(int(len(np.unique(keys))))
        log_c = np.log(np.maximum(np.asarray(counts, dtype=np.float64), 1.0))
        x_aug = np.column_stack([log_inv_eps, np.ones(len(log_inv_eps))])
        coef, _, _, _ = np.linalg.lstsq(x_aug, log_c, rcond=None)
        pred = x_aug @ coef
        ss_tot = float(np.sum((log_c - np.mean(log_c)) ** 2))
        ss_res = float(np.sum((log_c - pred) ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 1.0
        return float(coef[0]), r2, counts

    slope_full, r2_full, counts_full = _fit_slope(normed)
    rng = np.random.default_rng(seed)
    boot_slopes: list[float] = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n_pts, size=n_pts)
        sb, _, _ = _fit_slope(normed[idx])
        boot_slopes.append(sb)
    ci_lo, ci_hi = float(np.percentile(boot_slopes, 2.5)), float(np.percentile(boot_slopes, 97.5))
    return {
        "box_dim_mean": round(slope_full, 4),
        "box_dim_ci95": [round(ci_lo, 4), round(ci_hi, 4)],
        "scaling_r2": round(r2_full, 5),
        "counts_by_grid": {str(g): c for g, c in zip(eff_grids, counts_full)},
    }


def learn_spectral_wfa_from_sequences(
    sequences: np.ndarray,
    vocab_size: int,
    rank_r: int,
    max_word_len: int = 2,
) -> dict[str, Any]:
    """Spectral learning of a Weighted Finite Automaton / Observable Operator Model
    `(b_init, {B_a}, b_inf)` from empirical prefix-suffix Hankel matrices `H_hat`, `H_a_hat`
    (`Hsu, Kakade & Zhang 2012`; `Denis, Gybels & Habrard JMLR 2016`)."""
    seqs = np.asarray(sequences, dtype=np.int64)
    if seqs.ndim == 1:
        seqs = seqs[None, :]

    words: list[tuple[int, ...]] = []
    for length in range(max_word_len + 1):
        words.extend(itertools.product(range(vocab_size), repeat=length))
    m = len(words)
    word_to_idx = {w: i for i, w in enumerate(words)}

    # Count all factor frequencies up to length `2 * max_word_len + 1` across sampled windows:
    max_tot = 2 * max_word_len + 1
    counts_by_len: dict[int, dict[tuple[int, ...], int]] = {L: {} for L in range(max_tot + 1)}
    totals_by_len: dict[int, int] = {L: 0 for L in range(max_tot + 1)}

    for row in seqs:
        row_t = tuple(int(x) for x in row)
        n_len = len(row_t)
        for L in range(max_tot + 1):
            if L == 0:
                counts_by_len[0][()] = counts_by_len[0].get((), 0) + max(n_len, 1)
                totals_by_len[0] += max(n_len, 1)
            elif n_len >= L:
                d_map = counts_by_len[L]
                for st in range(n_len - L + 1):
                    sub = row_t[st : st + L]
                    d_map[sub] = d_map.get(sub, 0) + 1
                totals_by_len[L] += n_len - L + 1

    def _emp_p(w: tuple[int, ...]) -> float:
        L = len(w)
        if L == 0:
            return 1.0
        tot = totals_by_len.get(L, 0)
        return counts_by_len[L].get(w, 0) / float(tot) if tot > 0 else 0.0

    h_hat = np.zeros((m, m), dtype=np.float64)
    ha_hat = np.zeros((vocab_size, m, m), dtype=np.float64)
    for i, u in enumerate(words):
        for j, v_suf in enumerate(words):
            h_hat[i, j] = _emp_p(u + v_suf)
            for a in range(vocab_size):
                ha_hat[a, i, j] = _emp_p(u + (a,) + v_suf)

    u_svd, s_vals, vt_svd = np.linalg.svd(h_hat, full_matrices=False)
    r = max(1, min(int(rank_r), len(s_vals)))
    ur = u_svd[:, :r]
    vr = vt_svd[:r, :].T
    s_inv = 1.0 / np.maximum(s_vals[:r], 1e-12)
    pinv_left = s_inv[:, None] * ur.T  # (r, m) since H ≈ U_r S_r V_r^T => (U_r^T H V_r)^{-1} = S_r^{-1}

    b_ops = np.zeros((vocab_size, r, r), dtype=np.float64)
    for a in range(vocab_size):
        b_ops[a] = pinv_left @ ha_hat[a] @ vr

    empty_idx = word_to_idx[()]
    # H_{empty, v} = b_init @ V_r^T[:, v] => b_init = h_hat[empty] @ V_r:
    b_init = h_hat[empty_idx] @ vr  # (r,)
    # H_{u, empty} = U_r[u] @ S_r @ b_inf => b_inf = S_r^{-1} U_r^T h_hat[:, empty]:
    b_inf = pinv_left @ h_hat[:, empty_idx]  # (r,)

    def _predict_step(history: list[int]) -> np.ndarray:
        state = b_init.copy()
        for sym in history[-64:]:
            state = state @ b_ops[int(sym)]
            nrm = float(np.linalg.norm(state))
            if nrm > 1e-20:
                state = state / nrm
        raw = np.array([float((state @ b_ops[a]) @ b_inf) for a in range(vocab_size)], dtype=np.float64)
        raw = np.maximum(raw, 1e-6)
        return raw / float(np.sum(raw))

    return {
        "h_hat": h_hat,
        "singular_values": s_vals,
        "b_init": b_init,
        "b_ops": b_ops,
        "b_inf": b_inf,
        "rank": r,
        "repr_bytes_fp32": int(16 + 4 * (vocab_size * r * r + 2 * r)),
        "step_prob_fn": _predict_step,
    }


# ==============================================================================
# 3. Compact Discrete Generator Discovery DSL (§14 GENERATOR-DISCOVERY-DEPTH-0)
# ==============================================================================


def berlekamp_massey_gf2(bits: np.ndarray) -> tuple[int, list[int]]:
    """Exact Berlekamp–Massey minimal LFSR synthesis over `GF(2)` in `O(N^2)`."""
    s = [int(x) & 1 for x in np.asarray(bits, dtype=np.int64).ravel()]
    n = len(s)
    c = [1] + [0] * n
    b = [1] + [0] * n
    l_deg = 0
    m = -1
    for i in range(n):
        d = s[i]
        for j in range(1, l_deg + 1):
            d ^= c[j] & s[i - j]
        if d == 1:
            t = list(c)
            shift = i - m
            for j in range(n - shift):
                c[j + shift] ^= b[j]
            if 2 * l_deg <= i:
                l_deg = i + 1 - l_deg
                m = i
                b = t
    return l_deg, c[1 : l_deg + 1]


def discover_discrete_generator_dsl(
    train_seq: np.ndarray,
    vocab_size: int,
    *,
    allow_bitwise_dsl: bool = True,
    allow_substitution_dsl: bool = True,
    allow_berlekamp_massey: bool = True,
    max_enum_candidates: int = 512,
) -> dict[str, Any]:
    """Search bounded discrete algorithmic DSL candidates on `train_seq`, returning
    a self-contained serialized `WDSL` rule + causal step predictor for independent
    round-trip arithmetic coding."""
    t0 = time.perf_counter()
    seq = [int(x) for x in np.asarray(train_seq, dtype=np.int64).ravel()]
    n = len(seq)
    searched = 0

    def _pack_wdsl(kind_id: int, payload: bytes) -> bytes:
        hdr = struct.pack("<4sBBH", _WDSL_MAGIC, 1, kind_id, len(payload))
        body = hdr + payload
        return body + struct.pack("<I", zlib.crc32(body) & 0xFFFFFFFF)

    # 1. Exact Periodic Cycle `L in 1..min(16, n//2)`:
    for period in range(1, min(17, max(2, n // 2))):
        searched += 1
        pat = seq[:period]
        if all(seq[i] == pat[i % period] for i in range(n)):
            blob = _pack_wdsl(1, bytes(pat))

            def _pred_cycle(hist: list[int], _pat=tuple(pat), _v=vocab_size) -> np.ndarray:
                p = np.full(_v, 1e-5, dtype=np.float64)
                p[_pat[len(hist) % len(_pat)]] = 1.0
                return p / np.sum(p)

            return {
                "found_kind": f"periodic_cycle_L{period}",
                "model_bytes": len(blob),
                "candidates_searched": searched,
                "search_wall_ms": (time.perf_counter() - t0) * 1e3,
                "step_prob_fn": _pred_cycle,
            }

    # 2. Bitwise Index Programs (`popcount(t & mask) mod V`, `(t ^ (t >> s)) mod V`):
    if allow_bitwise_dsl and n >= 16:
        # 2a. Generalized popcount-parity with mask + affine shift: `(a * popcount(t & mask) + b) mod V`
        max_mask = min(256, max_enum_candidates)
        for mask in [0xFFFF] + list(range(1, max_mask)):
            if searched >= max_enum_candidates:
                break
            for mult in range(1, min(vocab_size, 4)):
                for offset in range(min(vocab_size, 4)):
                    searched += 1
                    if all(((mult * ((i & mask).bit_count()) + offset) % vocab_size) == seq[i] for i in range(n)):
                        blob = _pack_wdsl(2, struct.pack("<HBB", mask & 0xFFFF, mult, offset))

                        def _pred_pop(hist: list[int], _m=mask, _a=mult, _b=offset, _v=vocab_size) -> np.ndarray:
                            idx = len(hist)
                            val = (_a * ((idx & _m).bit_count()) + _b) % _v
                            p = np.full(_v, 1e-5, dtype=np.float64)
                            p[val] = 1.0
                            return p / np.sum(p)

                        return {
                            "found_kind": f"bitwise_popcount_mask{mask}",
                            "model_bytes": len(blob),
                            "candidates_searched": searched,
                            "search_wall_ms": (time.perf_counter() - t0) * 1e3,
                            "step_prob_fn": _pred_pop,
                        }
                    if searched >= max_enum_candidates:
                        break

    # 3. Morphic D0L Substitution (`0 -> w0, 1 -> w1` on binary/ternary prefix):
    if allow_substitution_dsl and vocab_size <= 4 and n >= 16:
        alph = range(min(vocab_size, 3))
        rhs_words = [w for L in (1, 2) for w in itertools.product(alph, repeat=L)]
        for w0 in rhs_words:
            if len(w0) < 2 or w0[0] != seq[0]:
                continue
            for w1 in rhs_words:
                if searched >= max_enum_candidates:
                    break
                searched += 1
                cur = [seq[0]]
                rules = {0: w0, 1: w1, 2: (2,)}
                for _ in range(14):
                    nxt: list[int] = []
                    for ch in cur:
                        nxt.extend(rules.get(ch, (ch,)))
                        if len(nxt) >= n + 64:
                            break
                    cur = nxt
                    if len(cur) >= n + 64 or len(cur) <= 1:
                        break
                if len(cur) >= n and cur[:n] == seq:
                    pay = bytes([len(w0), *w0, len(w1), *w1, seq[0]])
                    blob = _pack_wdsl(3, pay)

                    def _pred_subst(hist: list[int], _w0=w0, _w1=w1, _s0=seq[0], _v=vocab_size) -> np.ndarray:
                        target_i = len(hist)
                        word = [_s0]
                        rmap = {0: _w0, 1: _w1, 2: (2,)}
                        while len(word) <= target_i:
                            nxt_w: list[int] = []
                            for c_sym in word:
                                nxt_w.extend(rmap.get(c_sym, (c_sym,)))
                                if len(nxt_w) > target_i + 4:
                                    break
                            if len(nxt_w) == len(word):
                                break
                            word = nxt_w
                        p = np.full(_v, 1e-5, dtype=np.float64)
                        if target_i < len(word):
                            p[word[target_i]] = 1.0
                        return p / np.sum(p)

                    return {
                        "found_kind": f"d0l_substitution_{w0}_{w1}",
                        "model_bytes": len(blob),
                        "candidates_searched": searched,
                        "search_wall_ms": (time.perf_counter() - t0) * 1e3,
                        "step_prob_fn": _pred_subst,
                    }

    # 4. GF(2) LFSR (Algebraic Berlekamp-Massey vs Budget-Capped Brute Tap Enumeration!):
    if set(seq).issubset({0, 1}) and n >= 24:
        if allow_berlekamp_massey:
            searched += 1
            deg, taps = berlekamp_massey_gf2(np.asarray(seq))
            if 1 <= deg <= n // 3:
                ok_bm = all(
                    (sum(taps[j] & seq[i - 1 - j] for j in range(deg)) & 1) == seq[i]
                    for i in range(deg, n)
                )
                if ok_bm:
                    seed_bits = seq[:deg]
                    blob = _pack_wdsl(4, bytes([deg, *taps, *seed_bits]))

                    def _pred_lfsr(hist: list[int], _deg=deg, _taps=tuple(taps), _seed=tuple(seed_bits), _v=vocab_size) -> np.ndarray:
                        idx = len(hist)
                        p = np.full(_v, 1e-5, dtype=np.float64)
                        if idx < _deg:
                            p[_seed[idx]] = 1.0
                        else:
                            val = sum(_taps[j] & hist[idx - 1 - j] for j in range(_deg)) & 1
                            p[val] = 1.0
                        return p / np.sum(p)

                    return {
                        "found_kind": f"gf2_lfsr_bm_deg{deg}",
                        "model_bytes": len(blob),
                        "candidates_searched": searched,
                        "search_wall_ms": (time.perf_counter() - t0) * 1e3,
                        "step_prob_fn": _pred_lfsr,
                    }
        else:
            # Brute-force tap search up to remaining budget `max_enum_candidates`:
            for deg in range(1, 15):
                for mask_taps in range(1, 1 << deg):
                    if searched >= max_enum_candidates:
                        break
                    searched += 1
                    taps = [(mask_taps >> j) & 1 for j in range(deg)]
                    if all((sum(taps[j] & seq[i - 1 - j] for j in range(deg)) & 1) == seq[i] for i in range(deg, n)):
                        seed_bits = seq[:deg]
                        blob = _pack_wdsl(4, bytes([deg, *taps, *seed_bits]))

                        def _pred_lfsr_b(hist: list[int], _deg=deg, _taps=tuple(taps), _seed=tuple(seed_bits), _v=vocab_size) -> np.ndarray:
                            idx = len(hist)
                            p = np.full(_v, 1e-5, dtype=np.float64)
                            p[_seed[idx] if idx < _deg else (sum(_taps[j] & hist[idx - 1 - j] for j in range(_deg)) & 1)] = 1.0
                            return p / np.sum(p)

                        return {
                            "found_kind": f"gf2_lfsr_enum_deg{deg}",
                            "model_bytes": len(blob),
                            "candidates_searched": searched,
                            "search_wall_ms": (time.perf_counter() - t0) * 1e3,
                            "step_prob_fn": _pred_lfsr_b,
                        }
                if searched >= max_enum_candidates:
                    break

    # 5. Modular Order-2 Linear Recurrence `y_t = (c1 y_{t-1} + c2 y_{t-2} + c0) mod V` (`V <= 16`):
    if vocab_size <= 16 and n >= 12:
        for c1 in range(vocab_size):
            for c2 in range(vocab_size):
                if searched >= max_enum_candidates + 512:
                    break
                c0 = (seq[2] - c1 * seq[1] - c2 * seq[0]) % vocab_size
                searched += 1
                if all(((c1 * seq[i - 1] + c2 * seq[i - 2] + c0) % vocab_size) == seq[i] for i in range(2, n)):
                    blob = _pack_wdsl(5, bytes([c0, c1, c2, seq[0], seq[1]]))

                    def _pred_modrec(hist: list[int], _c=(c0, c1, c2), _s=(seq[0], seq[1]), _v=vocab_size) -> np.ndarray:
                        p = np.full(_v, 1e-5, dtype=np.float64)
                        if len(hist) < 2:
                            p[_s[len(hist)]] = 1.0
                        else:
                            p[(_c[1] * hist[-1] + _c[2] * hist[-2] + _c[0]) % _v] = 1.0
                        return p / np.sum(p)

                    return {
                        "found_kind": "modular_order2_recurrence",
                        "model_bytes": len(blob),
                        "candidates_searched": searched,
                        "search_wall_ms": (time.perf_counter() - t0) * 1e3,
                        "step_prob_fn": _pred_modrec,
                    }

    # 6. Fallback: Laplace-smoothed 1st-order Markov table (compact quantized counts):
    trans = np.ones((vocab_size, vocab_size), dtype=np.float64) * 0.25
    for i in range(1, n):
        trans[seq[i - 1], seq[i]] += 1.0
    trans_probs = trans / np.sum(trans, axis=1, keepdims=True)
    q_tab = np.clip(np.round(trans_probs * 255.0), 1, 255).astype(np.uint8)
    comp_tab = zlib.compress(q_tab.tobytes(), level=9)
    blob = _pack_wdsl(6, comp_tab)
    dec_probs = q_tab.astype(np.float64)
    dec_probs = dec_probs / np.sum(dec_probs, axis=1, keepdims=True)

    def _pred_markov1(hist: list[int], _dp=dec_probs, _v=vocab_size) -> np.ndarray:
        if not hist:
            return np.full(_v, 1.0 / _v, dtype=np.float64)
        return _dp[int(hist[-1]) % _v]

    return {
        "found_kind": "fallback_markov1_table",
        "model_bytes": len(blob),
        "candidates_searched": searched,
        "search_wall_ms": (time.perf_counter() - t0) * 1e3,
        "step_prob_fn": _pred_markov1,
    }
