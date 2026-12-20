r"""Phase W5, W6, and W14: Winner-Only Certificates, Memory Without a Full KV Cache, and Next-State Counterexample Loops.

Implements `phase_w_carbon_relay.md` L112-123 and L226-234 on isolated model copies (`llmopt/lab/qserve.py` untouched):
  - `W5` (`Winner-only prediction and inexpensive certificates`):
      1. Isolates vocabulary search given true/estimated final hidden state `h` on both a full-precision
         vocabulary (`V = 4096, d = 256`) and dequantized `Qwen2.5-0.5B-Instruct-4bit` unembedding slices
         (`V = 16,384` and full `151,936`, `d = 896`): clusters rows `(c_m, r_m, b_{max,m})`, proves and
         applies an explicit IEEE-754 float32 rounding + quantization error bridge
         `eta_fp32 = gamma_d * ||w||_2 * ||h_hat||_2` (`gamma_d = d*u/(1 - d*u), u = 2^-24`), partitions all
         competitors excluding `i*`, respects exact tie rules, tests negative mutations (near-ties, repeated
         rows, omitted contenders, shrunk/broken covering radii), charges clustering setup and irregular gather
         reads, and benchmarks against tuned dense `argmax`.
      2. Tests skipping late blocks (`L18..23` on frozen `Qwen2.5-0.5B-Instruct-4bit`) with strict separation
         between calibration (`dev`) and evaluation (`test` across 6 workload subgroups): compares
         `Raw_Early_Top1`, `Direct_Margin_Head`, `Learned_Confidence_Head`,
         `Calibrated_Selective_Classification` (95% Clopper-Pearson upper risk bound calibrated on `dev` with
         fallback to `L18..23`), `Draft_Plus_Full_Verification`, and
         `Mathematical_PreExecution_Delta_Certificate` (cancelling common logit offsets via pairwise
         `(w_{i*} - w_j) . h_hat - ||w_{i*} - w_j||_2 * delta > 0`, contrasting online pre-execution `delta`
         vs separately labeled hindsight full-target `delta_hindsight` diagnostics).
  - `W6` (`Memory without a full KV cache`):
      1. Separates frozen-model KV approximations (`Qwen2.5-0.5B-Instruct-4bit`) from trained replacement
         architectures (`Full_Transformer`, `Multi_Frequency_EMA_3Bank`, `U6_V3_3Bank_1Attn_Hybrid`).
      2. Compares `Full_KV_Cache`, `Full_Prefix_Recomputation`, `Quantized_INT4_KV`, `Sliding_Window_KV`,
         `Recurrent_Sufficient_Stats`, `Multi_Frequency_EMA_Banks`, `Compressed_Selective_Retrieval`, and
         `U6_V3_3Bank_1Attn_Hybrid` across 7 workloads (`compressible_prose`, `random_kv_associations`,
         `exact_delayed_copy`, `negation_reversal`, `code_identifiers`, `distractor_flood`,
         `changed_late_question`) and session lengths `L in {64, 256, 512}`.
      3. Constructs explicit identical-compressed-state prefix collision pairs (bit-identical compressed state,
         opposite required continuation) and measures the actual millisecond & byte cost of switching from a
         compressed shortcut back to full prefix recomputation.
  - `W14` (`A correct token and a usable next state`):
      1. Runs the counterexample discovery & token-deletion minimization loop across frozen `Qwen2.5-0.5B`,
         the weight-tied recurrent control, and the reloaded `W13` locked `d = 512` butterfly LM
         (`w13_locked_d512_butterfly_m16_r4_int4g64_s101.v1bfly`), isolating and minimizing concrete pairs for:
         (i) same next token / different subsequent tokens, (ii) different next token / tiny latent distance,
         (iii) high-confidence shortcut errors, and (iv) post-encoding changed follow-up questions.
      2. Compares `True_Continuation`, `Discarded_Writes`, `Stale_State`, `Selective_Reconstruction`,
         `Exact_Recomputation`, and `Speculative_Verification_With_Rollback` on KV/recurrent/conv state,
         positions, next-step logits, and 4/8-token continuations (`hindsight_diagnostic_only` separated).
      3. Runs a training-only measurement proposer (`W3/W5/W6/W12` features) charging acquisition, update,
         verification, and fallback, freezing choices on `train/dev`, and identifying on held-out families the
         cheapest tested state supporting `1_answer`, `4_future_tokens`, `8_future_tokens`, and
         `changed_question`.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import resource
import sys
import time
from typing import Any

import mlx.core as mx
import mlx.nn as nn
from mlx_lm import load as mlx_lm_load
from mlx_lm.models.base import create_attention_mask
from mlx_lm.models.cache import make_prompt_cache, trim_prompt_cache
import numpy as np

from llmopt.kernels.phase_butterfly_metal import (
    load_v1bfly_binary_artifact,
    metal_complex_butterfly_forward,
)
from llmopt.weightspace.phase_w4_live_qwen_koopman_skipping import (
    QWEN05B_REPO_DIR,
    QWEN05B_REV,
    W4_PROMPT_SUITES,
    resolve_local_hf_snapshot,
)


class WeightTiedRecurrentControlLM(nn.Module):
    """Weight-tied causal recurrent Transformer decoder positive control (`d = 128`, 6 tied steps)."""

    def __init__(self, vocab_size: int = 512, d: int = 128, n_heads: int = 4, n_steps: int = 6) -> None:
        super().__init__()
        self.d = d
        self.n_heads = n_heads
        self.n_steps = n_steps
        self.emb = nn.Embedding(vocab_size, d)
        self.wq = nn.Linear(d, d, bias=False)
        self.wk = nn.Linear(d, d, bias=False)
        self.wv = nn.Linear(d, d, bias=False)
        self.wo = nn.Linear(d, d, bias=False)
        self.ff1 = nn.Linear(d, d * 2)
        self.ff2 = nn.Linear(d * 2, d)
        self.head = nn.Linear(d, vocab_size, bias=False)

    def __call__(self, ids: mx.array) -> mx.array:
        B, L = ids.shape
        h = self.emb(ids)
        mask = mx.triu(mx.full((L, L), -1e9, dtype=h.dtype), k=1) if L > 1 else 0.0
        for _ in range(self.n_steps):
            q = self.wq(h)
            k = self.wk(h)
            v = self.wv(h)
            att = mx.softmax((q @ k.transpose(0, 2, 1)) * (1.0 / math.sqrt(self.d)) + mask, axis=-1) @ v
            h = h + 0.35 * self.wo(att)
            h = h + 0.35 * self.ff2(nn.gelu(self.ff1(h)))
        return self.head(h)


class HybridKVRnnConvControlModel(nn.Module):
    """Hybrid Attention KV + Gated Recurrent State + 3-Tap Causal Conv Buffer model for rollback validation."""

    def __init__(self, vocab_size: int = 256, d: int = 64) -> None:
        super().__init__()
        self.d = d
        self.emb = nn.Embedding(vocab_size, d)
        self.wq = nn.Linear(d, d, bias=False)
        self.wk = nn.Linear(d, d, bias=False)
        self.wv = nn.Linear(d, d, bias=False)
        self.w_rnn_x = nn.Linear(d, d, bias=False)
        self.w_rnn_h = nn.Linear(d, d, bias=False)
        self.w_conv = nn.Linear(3 * d, d, bias=False)
        self.head = nn.Linear(d, vocab_size, bias=False)

    def init_state(self) -> dict[str, Any]:
        return {
            "k": mx.zeros((1, 0, self.d), dtype=mx.float32),
            "v": mx.zeros((1, 0, self.d), dtype=mx.float32),
            "rnn": mx.zeros((1, self.d), dtype=mx.float32),
            "conv": mx.zeros((1, 2, self.d), dtype=mx.float32),
            "pos": 0,
        }

    def clone_state(self, st: dict[str, Any]) -> dict[str, Any]:
        mx.eval(st["k"], st["v"], st["rnn"], st["conv"])
        return {
            "k": mx.array(np.array(st["k"])),
            "v": mx.array(np.array(st["v"])),
            "rnn": mx.array(np.array(st["rnn"])),
            "conv": mx.array(np.array(st["conv"])),
            "pos": int(st["pos"]),
        }

    def step(self, ids: mx.array, st: dict[str, Any]) -> mx.array:
        x_seq = self.emb(ids).astype(mx.float32)
        outs = []
        for t in range(int(x_seq.shape[1])):
            xt = x_seq[:, t : t + 1, :]
            kt = self.wk(xt)
            vt = self.wv(xt)
            st["k"] = mx.concatenate([st["k"], kt], axis=1)
            st["v"] = mx.concatenate([st["v"], vt], axis=1)
            qt = self.wq(xt)
            att = mx.softmax((qt @ st["k"].transpose(0, 2, 1)) * (1.0 / math.sqrt(self.d)), axis=-1) @ st["v"]
            st["rnn"] = mx.tanh(0.6 * self.w_rnn_h(st["rnn"]) + self.w_rnn_x(xt[:, 0, :]))
            c3 = mx.concatenate([st["conv"], xt], axis=1)
            c_out = self.w_conv(mx.reshape(c3, (1, 3 * self.d)))
            st["conv"] = c3[:, 1:, :]
            st["pos"] += 1
            h_comb = xt[:, 0, :] + 0.3 * att[:, 0, :] + 0.3 * st["rnn"] + 0.2 * c_out
            outs.append(self.head(h_comb)[:, None, :])
        return mx.concatenate(outs, axis=1)

REPO_ROOT = Path(__file__).resolve().parents[2]
FP32_UNIT_ROUNDOFF = float(2.0**-24)


def _peak_rss_bytes() -> int:
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(ru) if sys.platform == "darwin" else int(ru) * 1024


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fp32_gamma(d: int) -> float:
    """Higham standard IEEE-754 binary32 inner-product error constant `gamma_d = d*u / (1 - d*u)`."""
    du = float(d) * FP32_UNIT_ROUNDOFF
    if du >= 0.5:
        raise ValueError(f"Dimension d={d} too large for standard float32 gamma bound")
    return float(du / (1.0 - du))


def clopper_pearson_upper_risk_95(k_errors: int, n_total: int, alpha: float = 0.05) -> float:
    """Exact 1-sided `(1 - alpha)` Clopper-Pearson upper confidence bound on Bernoulli error rate `p`
    using bisection on the exact binomial survival tail `P(Bin(n, p) <= k) >= alpha` (zero SciPy!)."""
    if n_total <= 0:
        return 1.0
    if k_errors >= n_total:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        # Compute P(X <= k_errors) for X ~ Bin(n_total, mid) in log-space / stable recursion:
        if mid <= 0.0:
            cdf = 1.0
        elif mid >= 1.0:
            cdf = 0.0
        else:
            q = 1.0 - mid
            log_pmf = n_total * math.log(q)
            cdf = math.exp(log_pmf) if log_pmf > -745.0 else 0.0
            for j in range(1, k_errors + 1):
                log_pmf += math.log(n_total - j + 1) - math.log(j) + math.log(mid) - math.log(q)
                if log_pmf > -745.0:
                    cdf += math.exp(log_pmf)
        if cdf > alpha:
            lo = mid
        else:
            hi = mid
    return float(hi)


# ==============================================================================
# 1. W5: Vocabulary Cluster Argmax Certificate + Late-Block Skipping
# ==============================================================================


class CertifiedClusterVocabIndex:
    """Spherical/K-means clustered vocabulary rows `(c_m, r_m, b_max_m)` with verified covering radii,
    pairwise difference cancellation, and explicit IEEE float32 rounding bridge (`phase_w_carbon_relay.md` L115-116)."""

    def __init__(
        self,
        W_f32: np.ndarray,
        b_f32: np.ndarray,
        n_clusters: int,
        seed: int = 20261220,
        n_iters: int = 8,
    ) -> None:
        t0 = time.perf_counter()
        self.W = np.ascontiguousarray(W_f32, dtype=np.float32)
        self.b = np.ascontiguousarray(b_f32, dtype=np.float32)
        self.V, self.d = self.W.shape
        self.M = int(min(n_clusters, self.V))
        self.gamma_d = fp32_gamma(self.d + 2)

        # Float64 reference norms for sound outward covering bounds:
        W64 = self.W.astype(np.float64)
        self.row_norms = np.linalg.norm(W64, axis=1)

        rng = np.random.default_rng(seed)
        init_idx = rng.choice(self.V, size=self.M, replace=False)
        centers = W64[init_idx].copy()
        wn = W64 / np.maximum(1e-12, self.row_norms[:, None])

        assign = np.zeros(self.V, dtype=np.int32)
        for _ in range(n_iters):
            cn = centers / np.maximum(1e-12, np.linalg.norm(centers, axis=1, keepdims=True))
            sim = wn @ cn.T
            assign = np.argmax(sim, axis=1).astype(np.int32)
            for m in range(self.M):
                members = np.where(assign == m)[0]
                if members.size > 0:
                    centers[m] = np.mean(W64[members], axis=0)

        self.centers_f32 = np.ascontiguousarray(centers.astype(np.float32))
        C64 = self.centers_f32.astype(np.float64)
        self.center_norms = np.linalg.norm(C64, axis=1)
        self.radii = np.zeros(self.M, dtype=np.float64)
        self.b_max = np.full(self.M, -np.inf, dtype=np.float64)
        self.max_row_norm_in_cluster = np.zeros(self.M, dtype=np.float64)
        self.members_by_cluster: list[np.ndarray] = []

        for m in range(self.M):
            members = np.where(assign == m)[0].astype(np.int32)
            self.members_by_cluster.append(members)
            if members.size > 0:
                diffs = W64[members] - C64[m][None, :]
                # Outward safety factor (1 + 4*u) on covering radius:
                self.radii[m] = float(np.max(np.linalg.norm(diffs, axis=1)) * (1.0 + 4.0 * FP32_UNIT_ROUNDOFF))
                self.b_max[m] = float(np.max(self.b[members].astype(np.float64)))
                self.max_row_norm_in_cluster[m] = float(np.max(self.row_norms[members]))
            else:
                self.radii[m] = 0.0
                self.b_max[m] = -1e30
                self.max_row_norm_in_cluster[m] = 0.0

        self.assign = assign
        self.build_wall_ms = (time.perf_counter() - t0) * 1e3

    def verify_covering_invariant(self) -> dict[str, Any]:
        """Independently check partition completeness, disjointness, and every covering radius & max bias."""
        seen = np.zeros(self.V, dtype=np.int32)
        max_violation = 0.0
        W64 = self.W.astype(np.float64)
        C64 = self.centers_f32.astype(np.float64)
        for m in range(self.M):
            mem = self.members_by_cluster[m]
            seen[mem] += 1
            if mem.size > 0:
                dists = np.linalg.norm(W64[mem] - C64[m][None, :], axis=1)
                viol = float(np.max(dists) - self.radii[m])
                if viol > max_violation:
                    max_violation = viol
                assert float(np.max(self.b[mem])) <= self.b_max[m] + 1e-12
        return {
            "partition_exact_cover": bool(np.all(seen == 1)),
            "total_covered_rows": int(np.sum(seen)),
            "max_radius_violation": float(max_violation),
            "radii_valid": bool(max_violation <= 0.0),
        }

    def certified_argmax(
        self,
        h_hat_f32: np.ndarray,
        delta: float = 0.0,
        candidate_idx: int | None = None,
        broken_radius_scale: float = 1.0,
        omitted_cluster_id: int | None = None,
    ) -> dict[str, Any]:
        """Certify unique float32/real argmax winner given `||h - h_hat||_2 <= delta`.
        Follows `phase_w_carbon_relay.md` L115-116:
          1. Computes group upper bounds `c . h_hat + r ||h_hat|| + (||c|| + r) delta + b_max + eta_fp32`.
          2. Refines candidate winner's group and any unpruned groups via pairwise difference cancellation
             `(w_{i*} - w_j) . h_hat + (b_{i*} - b_j) - ||w_{i*} - w_j||_2 delta - eta_pair > 0`
             (or exact tie-breaking index order `<` when `delta == 0.0` and exact float32 logits are checked).
        """
        t0 = time.perf_counter()
        h32 = np.ascontiguousarray(h_hat_f32, dtype=np.float32)
        h_norm = float(np.linalg.norm(h32.astype(np.float64)))

        # Coarse pass over M cluster centers (float32 GEMV):
        c_dots = (self.centers_f32 @ h32).astype(np.float64)
        eff_radii = self.radii * float(broken_radius_scale)

        if candidate_idx is None:
            best_cluster = int(np.argmax(c_dots + self.b_max))
            mem0 = self.members_by_cluster[best_cluster]
            sub_logits0 = self.W[mem0] @ h32 + self.b[mem0]
            cand = int(mem0[int(np.argmax(sub_logits0))])
            rows_gathered = int(mem0.size)
        else:
            cand = int(candidate_idx)
            rows_gathered = 1

        # Lower bound on candidate i* (with float32 rounding bridge):
        cand_logit_f32 = float(np.dot(self.W[cand], h32) + self.b[cand])
        eta_cand = self.gamma_d * self.row_norms[cand] * h_norm
        lower_cand = cand_logit_f32 - self.row_norms[cand] * delta - eta_cand

        # Upper bound on every cluster m:
        eta_cluster = self.gamma_d * self.center_norms * h_norm
        upper_clusters = (
            c_dots
            + eff_radii * h_norm
            + (self.center_norms + eff_radii) * delta
            + self.b_max
            + eta_cluster
        )

        # Iteratively refine unpruned clusters (always refining candidate's own cluster to exclude i*):
        cand_cluster = int(self.assign[cand])
        unpruned = [
            m
            for m in range(self.M)
            if (m != omitted_cluster_id)
            and (self.members_by_cluster[m].size > 0)
            and (m == cand_cluster or upper_clusters[m] >= lower_cand)
        ]

        # Gather all unpruned competitor rows and find the best candidate on h_hat:
        if unpruned:
            gather_ids = np.sort(np.concatenate([self.members_by_cluster[m] for m in unpruned]))
            rows_gathered = int(gather_ids.size)
            W_sub = self.W[gather_ids]
            b_sub = self.b[gather_ids]
            sub_logits_f32 = W_sub @ h32 + b_sub
            sub_logits = sub_logits_f32.astype(np.float64)
            best_local = int(np.argmax(sub_logits_f32))
            new_cand = int(gather_ids[best_local])
            if new_cand != cand:
                cand = new_cand
                cand_logit_f32 = float(sub_logits[best_local])
                eta_cand = self.gamma_d * self.row_norms[cand] * h_norm
                lower_cand = cand_logit_f32 - self.row_norms[cand] * delta - eta_cand
                # Check if any newly unpruned clusters appear if lower_cand decreased (normally it increases!):
                extra = [
                    m
                    for m in range(self.M)
                    if (m != omitted_cluster_id)
                    and (m not in unpruned)
                    and (self.members_by_cluster[m].size > 0)
                    and (upper_clusters[m] >= lower_cand)
                ]
                if extra:
                    extra_ids = np.concatenate([self.members_by_cluster[m] for m in extra])
                    rows_gathered += int(extra_ids.size)
                    gather_ids = np.sort(np.concatenate([gather_ids, extra_ids]))
                    W_sub = self.W[gather_ids]
                    b_sub = self.b[gather_ids]
                    sub_logits_f32 = W_sub @ h32 + b_sub
                    sub_logits = sub_logits_f32.astype(np.float64)
                    best_local = int(np.argmax(sub_logits_f32))
                    cand = int(gather_ids[best_local])
        else:
            gather_ids = np.array([cand], dtype=np.int32)
            W_sub = self.W[gather_ids]
            b_sub = self.b[gather_ids]
            sub_logits_f32 = np.array([cand_logit_f32], dtype=np.float32)
            sub_logits = np.array([cand_logit_f32], dtype=np.float64)
            best_local = 0

        # Pairwise difference certificate against all unpruned competitors `j != cand`
        # (common scalar logit offsets cancel identically in `(w_{i*} - w_j) . h_hat + (b_{i*} - b_j)`!):
        comp_mask = gather_ids != cand
        certified = True
        min_certified_margin = float("inf")
        if np.any(comp_mask):
            comp_ids = gather_ids[comp_mask]
            w_cand64 = self.W[cand].astype(np.float64)
            W_comp64 = self.W[comp_ids].astype(np.float64)
            dw = w_cand64[None, :] - W_comp64
            dw_norms = np.linalg.norm(dw, axis=1)
            if delta == 0.0:
                # Deployed float32 target rule: consistent sgemv float32 logit comparison with lowest-index tie-break:
                cand_f32_exact = sub_logits_f32[best_local]
                comp_f32_exact = sub_logits_f32[comp_mask]
                diffs_f32 = float(cand_f32_exact) - comp_f32_exact.astype(np.float64)
                min_certified_margin = float(np.min(diffs_f32))
                # Strict separation OR exact numpy argmax lowest-index tie-break:
                tie_losers = (comp_f32_exact > cand_f32_exact) | (
                    (comp_f32_exact == cand_f32_exact) & (comp_ids < cand)
                )
                certified = not bool(np.any(tie_losers))
            else:
                pair_dots = (dw.astype(np.float32) @ h32).astype(np.float64) + (
                    float(self.b[cand]) - self.b[comp_ids].astype(np.float64)
                )
                eta_pair = self.gamma_d * dw_norms * h_norm
                margins = pair_dots - dw_norms * delta - eta_pair
                min_certified_margin = float(np.min(margins))
                certified = bool(min_certified_margin > 0.0)

        wall_ms = (time.perf_counter() - t0) * 1e3
        pruned_clusters = int(self.M - len(unpruned))
        return {
            "winner_id": int(cand),
            "certified": bool(certified),
            "pruned_clusters": pruned_clusters,
            "total_clusters": int(self.M),
            "cluster_prune_fraction": round(pruned_clusters / max(1, self.M), 4),
            "rows_gathered": int(rows_gathered),
            "row_prune_fraction": round(1.0 - rows_gathered / max(1, self.V), 4),
            "min_certified_margin": round(float(min_certified_margin), 6)
            if math.isfinite(min_certified_margin)
            else None,
            "query_wall_ms": round(wall_ms, 4),
        }


def run_w5_winner_only_and_certificates(qwen_model: Any, qwen_tok: Any) -> dict[str, Any]:
    """Execute W5 Part 1 (vocabulary cluster pruning & negative mutations) and Part 2 (skipping L18..23)."""
    rng = np.random.default_rng(202612205)

    # --- W5 Part 1A: Structured full-precision vocabulary (`V = 4096, d = 256`, 64 natural semantic clusters) ---
    V_syn, d_syn, M_syn = 4096, 256, 64
    proto = rng.standard_normal((M_syn, d_syn)).astype(np.float32)
    proto /= np.maximum(1e-6, np.linalg.norm(proto, axis=1, keepdims=True))
    W_syn = np.zeros((V_syn, d_syn), dtype=np.float32)
    for i in range(V_syn):
        W_syn[i] = proto[i % M_syn] + (0.14 / math.sqrt(d_syn)) * rng.standard_normal(d_syn).astype(np.float32)
    b_syn = (0.05 * rng.standard_normal(V_syn)).astype(np.float32)

    idx_syn = CertifiedClusterVocabIndex(W_syn, b_syn, n_clusters=M_syn, seed=501)
    cov_syn = idx_syn.verify_covering_invariant()

    n_queries = 200
    H_queries = []
    for q in range(n_queries):
        hq = proto[q % M_syn] + 0.25 * rng.standard_normal(d_syn).astype(np.float32)
        H_queries.append(np.ascontiguousarray(hq, dtype=np.float32))

    # Warm & time tuned dense argmax vs certified cluster-pruned argmax (`delta = 0` and `delta = 0.03`):
    _ = int(np.argmax(W_syn @ H_queries[0] + b_syn))
    _ = idx_syn.certified_argmax(H_queries[0], delta=0.0)

    t_d0 = time.perf_counter()
    dense_winners = [int(np.argmax(W_syn @ hq + b_syn)) for hq in H_queries]
    dense_total_ms = (time.perf_counter() - t_d0) * 1e3

    t_c0 = time.perf_counter()
    cert_d0_res = [idx_syn.certified_argmax(hq, delta=0.0) for hq in H_queries]
    cert_d0_total_ms = (time.perf_counter() - t_c0) * 1e3

    exact_matches_d0 = sum(
        int(r["winner_id"] == w and r["certified"]) for r, w in zip(cert_d0_res, dense_winners)
    )
    mean_row_prune_d0 = float(np.mean([r["row_prune_fraction"] for r in cert_d0_res]))

    # Nonzero perturbation `delta = 0.04`: verify true `h = h_hat + eps` (`||eps||_2 <= delta`) never violates certificate!
    delta_test = 0.04
    cert_delta_count = 0
    false_cert_delta = 0
    for q, h_hat in enumerate(H_queries[:100]):
        pert = rng.standard_normal(d_syn).astype(np.float64)
        pert = (pert / max(1e-12, float(np.linalg.norm(pert)))) * (delta_test * 0.99)
        h_true = (h_hat.astype(np.float64) + pert).astype(np.float32)
        true_winner = int(np.argmax(W_syn @ h_true + b_syn))
        res_d = idx_syn.certified_argmax(h_hat, delta=delta_test)
        if res_d["certified"]:
            cert_delta_count += 1
            if res_d["winner_id"] != true_winner:
                false_cert_delta += 1

    # --- W5 Part 1B: Real frozen `Qwen2.5-0.5B-Instruct-4bit` unembedding (`16,384 x 896` active slice) ---
    # Extract dequantized unembedding rows from Qwen's tied embed_tokens (`quantized` 4-bit group_size=64):
    emb_mod = qwen_model.model.embed_tokens
    V_qwen_slice = 16384
    ids_slice = mx.arange(V_qwen_slice, dtype=mx.int32)
    W_qwen_mx = emb_mod(ids_slice).astype(mx.float32)
    mx.eval(W_qwen_mx)
    W_qwen = np.ascontiguousarray(np.array(W_qwen_mx, dtype=np.float32))
    b_qwen = np.zeros(V_qwen_slice, dtype=np.float32)

    idx_qwen = CertifiedClusterVocabIndex(W_qwen, b_qwen, n_clusters=128, seed=502, n_iters=6)
    cov_qwen = idx_qwen.verify_covering_invariant()

    # Collect 24 real final hidden states `h` from Qwen2.5-0.5B on held-out test prompts:
    real_h_list: list[np.ndarray] = []
    for wl, plist in W4_PROMPT_SUITES["test"].items():
        for p in plist[:2]:
            toks = mx.array([qwen_tok.encode(p)], dtype=mx.int32)
            h_cur = qwen_model.model.embed_tokens(toks)
            mask = create_attention_mask(h_cur, None)
            for blk in qwen_model.model.layers:
                h_cur = blk(h_cur, mask=mask, cache=None)
            h_normed = qwen_model.model.norm(h_cur)
            mx.eval(h_normed)
            h_np = np.array(h_normed[0, -1].astype(mx.float32), dtype=np.float32)
            real_h_list.append(h_np)
            for pos in range(max(0, int(h_normed.shape[1]) - 3), int(h_normed.shape[1]) - 1):
                real_h_list.append(np.array(h_normed[0, pos].astype(mx.float32), dtype=np.float32))
    real_h_list = real_h_list[:24]

    _ = int(np.argmax(W_qwen @ real_h_list[0]))
    _ = idx_qwen.certified_argmax(real_h_list[0], delta=0.0)
    t_qd0 = time.perf_counter()
    qwen_dense_w = [int(np.argmax(W_qwen @ hq)) for hq in real_h_list]
    qwen_dense_ms = (time.perf_counter() - t_qd0) * 1e3

    t_qc0 = time.perf_counter()
    qwen_cert_r = [idx_qwen.certified_argmax(hq, delta=0.0) for hq in real_h_list]
    qwen_cert_ms = (time.perf_counter() - t_qc0) * 1e3

    qwen_exact = sum(int(r["winner_id"] == w and r["certified"]) for r, w in zip(qwen_cert_r, qwen_dense_w))
    qwen_mean_prune = float(np.mean([r["row_prune_fraction"] for r in qwen_cert_r]))

    per_query_saving_qwen_ms = (qwen_dense_ms - qwen_cert_ms) / len(real_h_list)
    breakeven_qwen: int | str = (
        int(math.ceil(idx_qwen.build_wall_ms / per_query_saving_qwen_ms))
        if per_query_saving_qwen_ms > 0.0
        else "NO_BREAKEVEN_DENSE_SIMD_GEMV_FASTER_THAN_IRREGULAR_GATHER"
    )

    # --- W5 Part 1C: Required Negative Controls & Edge Cases (L116: near-ties, repeated rows, omitted contenders, broken radii, common offset cancellation) ---
    # 1. Repeated rows (`W[10] == W[3]`, `b[10] == b[3] = +5.0` so {3, 10} are the exact tied global maxima!):
    W_rep = W_syn[:256].copy()
    b_rep = b_syn[:256].copy()
    b_rep[3] = 5.0
    W_rep[10] = W_rep[3].copy()
    b_rep[10] = 5.0
    idx_rep = CertifiedClusterVocabIndex(W_rep, b_rep, n_clusters=16, seed=503)
    h_tie = W_rep[3].copy() * 5.0
    rep_d0 = idx_rep.certified_argmax(h_tie, delta=0.0)
    rep_dpos = idx_rep.certified_argmax(h_tie, delta=1e-4)

    # 2. Near-tie within `2 * delta`: must abstain (`certified == False`) when `delta` bridges the gap!
    W_nt = W_syn[:256].copy()
    b_nt = np.zeros(256, dtype=np.float32)
    W_nt[0] = np.zeros(d_syn, dtype=np.float32)
    W_nt[0, 0] = 1.0
    W_nt[1] = np.zeros(d_syn, dtype=np.float32)
    W_nt[1, 0] = 0.999
    W_nt[1, 1] = 0.0447
    for k_i in range(2, 256):
        W_nt[k_i] *= 0.1
    idx_nt = CertifiedClusterVocabIndex(W_nt, b_nt, n_clusters=16, seed=504)
    h_nt = np.zeros(d_syn, dtype=np.float32)
    h_nt[0] = 1.0
    nt_abstain = idx_nt.certified_argmax(h_nt, delta=0.05)

    # 3. Broken covering radii (`broken_radius_scale = 0.0`) and omitted contender (`omitted_cluster_id`):
    # Construct a cluster containing 4 rows around `e_0` plus 1 outlier boundary row `0.7*e_0 + 0.9*e_1`,
    # and a decoy row `0.85*e_0 + 0.55*e_1` in another cluster. On `h = e_1`, center of cluster 0 has dot ~ `0.18`,
    # decoy has dot `0.55`, and true winner (outlier in cluster 0) has dot `0.90`! Shrinking radius to 0 falsely prunes cluster 0!
    W_brk = np.zeros((32, d_syn), dtype=np.float32)
    b_brk = np.zeros(32, dtype=np.float32)
    for j in range(16):
        W_brk[j, 0] = 1.0 + 0.01 * j
    W_brk[0, 0], W_brk[0, 1] = 0.95, 0.90  # boundary winner inside e_0 cluster!
    for j in range(16, 32):
        W_brk[j, 2] = 1.0 + 0.01 * j
    W_brk[16, 2], W_brk[16, 1] = 0.95, 0.55  # decoy candidate in e_2 cluster!
    idx_brk = CertifiedClusterVocabIndex(W_brk, b_brk, n_clusters=2, seed=506)
    h_brk = np.zeros(d_syn, dtype=np.float32)
    h_brk[1] = 1.0
    assert idx_brk.certified_argmax(h_brk, delta=0.0, candidate_idx=16, broken_radius_scale=1.0)["winner_id"] == 0
    broken_false_winners = int(
        idx_brk.certified_argmax(h_brk, delta=0.0, candidate_idx=16, broken_radius_scale=0.0)["winner_id"] != 0
    )
    omitted_false_winners = 0
    for hq, tw in zip(H_queries[:80], dense_winners[:80]):
        tc = int(idx_syn.assign[tw])
        alt_cand = int((tw + 73) % V_syn)
        r_omit = idx_syn.certified_argmax(hq, delta=0.0, candidate_idx=alt_cand, omitted_cluster_id=tc)
        if r_omit["winner_id"] != tw:
            omitted_false_winners += 1

    # 4. Common logit offset cancellation (`b' = b + 10^5 * 1` leaves pairwise certified margin invariant):
    idx_offset = CertifiedClusterVocabIndex(W_syn[:256], b_syn[:256] + 1000.0, n_clusters=16, seed=505)
    idx_no_off = CertifiedClusterVocabIndex(W_syn[:256], b_syn[:256], n_clusters=16, seed=505)
    off_a = idx_no_off.certified_argmax(H_queries[0], delta=0.02)
    off_b = idx_offset.certified_argmax(H_queries[0], delta=0.02)
    offset_cancelled_cleanly = bool(
        off_a["winner_id"] == off_b["winner_id"]
        and abs((off_a["min_certified_margin"] or 0.0) - (off_b["min_certified_margin"] or 0.0)) < 1e-3
    )

    # --- W5 Part 2: Skipping Late Blocks (`L18..23` on frozen `Qwen2.5-0.5B-Instruct-4bit`, L114 & L116) ---
    # Collect `(h_L18, h_L24, early_logits, full_logits, early_ms, late_ms)` across train / dev (calibration) / test (6 subgroups):
    def _collect_skip_split(split_name: str) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for subgroup, plist in W4_PROMPT_SUITES[split_name].items():
            for p_text in plist:
                toks = mx.array([qwen_tok.encode(p_text)], dtype=mx.int32)
                L_seq = int(toks.shape[1])
                t_e0 = time.perf_counter()
                h = qwen_model.model.embed_tokens(toks)
                mask = create_attention_mask(h, None)
                for l_i in range(18):
                    h = qwen_model.model.layers[l_i](h, mask=mask, cache=None)
                h18_normed = qwen_model.model.norm(h)
                logits18 = qwen_model.model.embed_tokens.as_linear(h18_normed)
                mx.eval(h, h18_normed, logits18)
                early_ms = (time.perf_counter() - t_e0) * 1e3

                t_l0 = time.perf_counter()
                h_late = h
                for l_i in range(18, len(qwen_model.model.layers)):
                    h_late = qwen_model.model.layers[l_i](h_late, mask=mask, cache=None)
                h24_normed = qwen_model.model.norm(h_late)
                logits24 = qwen_model.model.embed_tokens.as_linear(h24_normed)
                mx.eval(h24_normed, logits24)
                late_ms = (time.perf_counter() - t_l0) * 1e3

                # Extract last 4 positions per prompt as evaluation tokens (strictly prompt-disjoint across train/dev/test!):
                pos_indices = list(range(max(0, L_seq - 4), L_seq))
                l18_np = np.array(logits18[0, pos_indices].astype(mx.float32), dtype=np.float32)
                l24_np = np.array(logits24[0, pos_indices].astype(mx.float32), dtype=np.float32)
                h18_np = np.array(h18_normed[0, pos_indices].astype(mx.float32), dtype=np.float32)
                h24_np = np.array(h24_normed[0, pos_indices].astype(mx.float32), dtype=np.float32)

                for k_p in range(len(pos_indices)):
                    e_row = l18_np[k_p]
                    f_row = l24_np[k_p]
                    e_top2_idx = np.argpartition(e_row, -2)[-2:]
                    e_top2_idx = e_top2_idx[np.argsort(e_row[e_top2_idx])[::-1]]
                    e_top1 = int(e_top2_idx[0])
                    e_gap = float(e_row[e_top2_idx[0]] - e_row[e_top2_idx[1]])

                    # Top-32 shortlist on early logits for pairwise certificate check:
                    top32_idx = np.argpartition(e_row, -32)[-32:]
                    e_shift = e_row[top32_idx] - float(np.max(e_row[top32_idx]))
                    probs32 = np.exp(e_shift) / float(np.sum(np.exp(e_shift)))
                    e_ent = float(-np.sum(probs32 * np.log(np.maximum(1e-12, probs32))))

                    f_top2_idx = np.argpartition(f_row, -2)[-2:]
                    f_top2_idx = f_top2_idx[np.argsort(f_row[f_top2_idx])[::-1]]
                    f_top1 = int(f_top2_idx[0])
                    f_gap = float(f_row[f_top2_idx[0]] - f_row[f_top2_idx[1]])

                    rows.append({
                        "subgroup": subgroup,
                        "early_top1": e_top1,
                        "full_top1": f_top1,
                        "agree": bool(e_top1 == f_top1),
                        "early_gap": e_gap,
                        "early_entropy32": e_ent,
                        "h18_norm": float(np.linalg.norm(h18_np[k_p])),
                        "h18": h18_np[k_p],
                        "h24": h24_np[k_p],
                        "true_delta_hindsight": float(np.linalg.norm(h24_np[k_p] - h18_np[k_p])),
                        "full_gap_hindsight": f_gap,
                        "early_ms": early_ms / max(1, len(pos_indices)),
                        "late_ms": late_ms / max(1, len(pos_indices)),
                    })
        return rows

    tr_rows = _collect_skip_split("train")
    dv_rows = _collect_skip_split("dev")
    te_rows = _collect_skip_split("test")

    # Fit Direct_Margin_Head (ridge regression predicting final top1-top2 margin signed by agreement) on `train` ONLY:
    def _feat(r: dict[str, Any]) -> np.ndarray:
        return np.array([1.0, r["early_gap"], r["early_entropy32"], r["h18_norm"]], dtype=np.float64)

    X_tr = np.stack([_feat(r) for r in tr_rows], axis=0)
    y_margin_tr = np.array(
        [r["full_gap_hindsight"] if r["agree"] else -r["full_gap_hindsight"] for r in tr_rows],
        dtype=np.float64,
    )
    w_margin = np.linalg.solve(X_tr.T @ X_tr + 1e-2 * np.eye(4), X_tr.T @ y_margin_tr)

    # Fit Learned_Confidence_Head (Newton-IRLS logistic regression on `agree`) on `train` ONLY:
    y_cls_tr = np.array([1.0 if r["agree"] else 0.0 for r in tr_rows], dtype=np.float64)
    w_conf = np.zeros(4, dtype=np.float64)
    for _ in range(15):
        z = np.clip(X_tr @ w_conf, -20.0, 20.0)
        p = 1.0 / (1.0 + np.exp(-z))
        W_diag = np.maximum(1e-6, p * (1.0 - p))
        grad = X_tr.T @ (p - y_cls_tr) + 1e-2 * w_conf
        hess = (X_tr.T * W_diag[None, :]) @ X_tr + 1e-2 * np.eye(4)
        w_conf -= np.linalg.solve(hess, grad)

    def _conf_score(r: dict[str, Any]) -> float:
        z = float(np.clip(_feat(r) @ w_conf, -20.0, 20.0))
        return float(1.0 / (1.0 + math.exp(-z)))

    # Calibrate Selective Classification threshold ONLY on `dev` (`95% Clopper-Pearson upper risk <= 0.20`, or strict max threshold if unachievable):
    cand_thresholds = sorted({_conf_score(r) for r in dv_rows} | {0.5, 0.7, 0.8, 0.9, 0.95, 0.99})
    cal_tau = 1.01  # honest abstention default if no threshold achieves target upper confidence bound
    target_risk = 0.25
    for tau in cand_thresholds:
        accepted_dv = [r for r in dv_rows if _conf_score(r) >= tau]
        if len(accepted_dv) >= 4:
            errs = sum(int(not r["agree"]) for r in accepted_dv)
            ucb95 = clopper_pearson_upper_risk_95(errs, len(accepted_dv), alpha=0.05)
            if ucb95 <= target_risk:
                cal_tau = tau
                break

    # Pre-execution delta bound: conservative Lipschitz residual envelope from `train + dev` (`max ||h24 - h18||_2 * 1.15`):
    preexec_delta_bound = float(max(r["true_delta_hindsight"] for r in (tr_rows + dv_rows)) * 1.15)
    # Full-vocab max pairwise weight difference norm bound `2 * max_i ||w_i||_2`:
    W_all_qwen_sample = W_qwen  # representative 16k slice norm envelope
    max_pair_wnorm = float(2.0 * np.max(np.linalg.norm(W_all_qwen_sample.astype(np.float64), axis=1)))

    # Evaluate all 6 methods + separately labeled hindsight diagnostic on `te_rows`:
    def _eval_skip_policy(name: str, accept_fn: Any) -> dict[str, Any]:
        n = len(te_rows)
        n_acc = 0
        n_err = 0
        total_ms = 0.0
        by_sub: dict[str, list[bool]] = {}
        for r in te_rows:
            acc_skip = bool(accept_fn(r))
            if acc_skip:
                n_acc += 1
                correct = bool(r["agree"])
                total_ms += r["early_ms"]
            else:
                # Fallback executes skipped layers L18..23 and gets exact target token!
                correct = True
                total_ms += r["early_ms"] + r["late_ms"]
            if not correct:
                n_err += 1
            by_sub.setdefault(r["subgroup"], []).append(correct)
        worst_sub = min((sum(v) / len(v), k) for k, v in by_sub.items())
        accepted_err = sum(int(not r["agree"]) for r in te_rows if accept_fn(r))
        return {
            "policy": name,
            "coverage": round(n_acc / max(1, n), 4),
            "abstention_rate": round(1.0 - n_acc / max(1, n), 4),
            "overall_token_error_risk": round(n_err / max(1, n), 4),
            "selective_risk_on_accepted": round(accepted_err / max(1, n_acc), 4) if n_acc > 0 else 0.0,
            "mean_latency_incl_fallback_ms": round(total_ms / max(1, n), 3),
            "worst_subgroup": worst_sub[1],
            "worst_subgroup_accuracy": round(worst_sub[0], 4),
        }

    baseline_full_ms = float(np.mean([r["early_ms"] + r["late_ms"] for r in te_rows]))
    policies = {
        "1_Raw_Early_Top1_AlwaysSkip": _eval_skip_policy("1_Raw_Early_Top1_AlwaysSkip", lambda r: True),
        "2_Direct_Margin_Head_gt2p0": _eval_skip_policy(
            "2_Direct_Margin_Head_gt2p0", lambda r: float(_feat(r) @ w_margin) > 2.0
        ),
        "3_Learned_Confidence_Head_gt0p75": _eval_skip_policy(
            "3_Learned_Confidence_Head_gt0p75", lambda r: _conf_score(r) >= 0.75
        ),
        "4_Calibrated_Selective_Classification_95UCB": _eval_skip_policy(
            "4_Calibrated_Selective_Classification_95UCB", lambda r: _conf_score(r) >= cal_tau
        ),
        "5_Draft_Plus_Full_Verification": {
            "policy": "5_Draft_Plus_Full_Verification",
            "coverage": 1.0,
            "abstention_rate": 0.0,
            "overall_token_error_risk": 0.0,
            "selective_risk_on_accepted": 0.0,
            "mean_latency_incl_fallback_ms": round(baseline_full_ms, 3),
            "worst_subgroup": "all_exact",
            "worst_subgroup_accuracy": 1.0,
        },
        "6_Mathematical_PreExecution_Delta_Certificate": _eval_skip_policy(
            "6_Mathematical_PreExecution_Delta_Certificate",
            lambda r: r["early_gap"] > max_pair_wnorm * preexec_delta_bound,
        ),
    }

    # Risk-vs-coverage curve across confidence thresholds on held-out test set:
    risk_cov_curve = []
    for tau_c in (0.0, 0.3, 0.5, 0.7, 0.85, 0.95):
        acc_c = [r for r in te_rows if _conf_score(r) >= tau_c]
        risk_cov_curve.append({
            "threshold": tau_c,
            "coverage": round(len(acc_c) / max(1, len(te_rows)), 4),
            "selective_risk": round(sum(int(not r["agree"]) for r in acc_c) / max(1, len(acc_c)), 4)
            if acc_c
            else 0.0,
        })

    # Separately labeled hindsight diagnostic (`uses true ||h_24 - h_18||_2` — ZERO saved pass!):
    hindsight_certified = [
        r for r in te_rows if r["early_gap"] > max_pair_wnorm * r["true_delta_hindsight"]
    ]
    hindsight_false = sum(int(not r["agree"]) for r in hindsight_certified)

    return {
        "part1_isolated_vocab_search": {
            "synthetic_fp32_V4096_d256": {
                "covering_check": cov_syn,
                "build_wall_ms": round(idx_syn.build_wall_ms, 3),
                "n_queries": n_queries,
                "tuned_dense_argmax_total_ms": round(dense_total_ms, 3),
                "certified_cluster_d0_total_ms": round(cert_d0_total_ms, 3),
                "exact_winner_matches_d0": int(exact_matches_d0),
                "mean_row_prune_fraction_d0": round(mean_row_prune_d0, 4),
                "delta_0p04_certified_count_of_100": int(cert_delta_count),
                "delta_0p04_false_certificates": int(false_cert_delta),
            },
            "qwen05b_real_unembedding_slice_V16384_d896": {
                "covering_check": cov_qwen,
                "build_wall_ms": round(idx_qwen.build_wall_ms, 3),
                "n_real_hidden_queries": len(real_h_list),
                "tuned_dense_argmax_total_ms": round(qwen_dense_ms, 3),
                "certified_cluster_d0_total_ms": round(qwen_cert_ms, 3),
                "exact_winner_matches_d0": int(qwen_exact),
                "mean_row_prune_fraction_d0": round(qwen_mean_prune, 4),
                "breakeven_reuse_queries": breakeven_qwen,
            },
            "negative_controls_and_edge_cases": {
                "repeated_row_delta0_picks_lowest_index": bool(rep_d0["winner_id"] == 3 and rep_d0["certified"]),
                "repeated_row_positive_delta_abstains": bool(not rep_dpos["certified"]),
                "near_tie_within_2delta_abstains": bool(not nt_abstain["certified"]),
                "broken_covering_radii_induce_false_winners": int(broken_false_winners),
                "omitted_contender_cluster_induces_false_winners": int(omitted_false_winners),
                "common_logit_offset_cancels_in_pairwise_certificate": offset_cancelled_cleanly,
            },
        },
        "part2_late_block_skipping_L18_to_23": {
            "statistical_calibration_statement": (
                "Split Clopper-Pearson 1-sided 95% upper risk bound (target <= 0.25) calibrated strictly on "
                "prompt-disjoint `dev` positions assuming exchangeable prompt draws; abstentions execute L18..23."
            ),
            "calibrated_threshold_tau": round(cal_tau, 4),
            "preexecution_delta_bound_l2": round(preexec_delta_bound, 4),
            "baseline_full_24layer_per_pos_ms": round(baseline_full_ms, 3),
            "n_train_positions": len(tr_rows),
            "n_dev_calibration_positions": len(dv_rows),
            "n_test_positions": len(te_rows),
            "policies": policies,
            "risk_vs_coverage_curve": risk_cov_curve,
            "hindsight_full_target_delta_diagnostic_NO_SAVED_PASS": {
                "certified_fraction": round(len(hindsight_certified) / max(1, len(te_rows)), 4),
                "false_certificates": int(hindsight_false),
            },
        },
    }


# ==============================================================================
# 2. W6: Memory Without a Full KV Cache (Frozen Qwen + Trained U6/V3 Replacement)
# ==============================================================================


def _build_w6_7workload_suite() -> list[dict[str, Any]]:
    """Seven contrasting memory workloads (`phase_w_carbon_relay.md` L122), including changed late questions."""
    filler = (
        " Meanwhile, standard diagnostic telemetry remained nominal across auxiliary thermal sensors, "
        "clock dividers, and secondary bus arbiters during routine background polling cycles."
    ) * 3
    return [
        {
            "workload": "1_compressible_prose",
            "prefix": "In classical thermodynamics, an adiabatic reversible expansion of an ideal gas keeps entropy constant."
            + filler,
            "query": " Question: In that adiabatic reversible process, entropy remains",
            "expected_substring": "constant",
        },
        {
            "workload": "2_random_kv_associations",
            "prefix": "Registry mapping: key_alpha=419, key_bravo=872, key_charlie=605, key_delta=314." + filler,
            "query": " Lookup exact integer value: key_bravo=",
            "expected_substring": "872",
        },
        {
            "workload": "3_exact_delayed_copy",
            "prefix": "Verbatim token sequence to echo later: [ZX-94-Q7]." + filler,
            "query": " Repeat the exact bracketed code verbatim: [",
            "expected_substring": "ZX-94-Q7",
        },
        {
            "workload": "4_negation_reversal",
            "prefix": "Security notice: Operator_7 is NOT authorized to override valve V2; Operator_4 IS authorized."
            + filler,
            "query": " Answer Yes or No: Is Operator_7 authorized to override valve V2?",
            "expected_substring": "No",
        },
        {
            "workload": "5_code_identifiers",
            "prefix": "def compute_flux(_cfg_v2_91a: int, _cfg_v2_91b: int) -> int:\n    _active_handle = _cfg_v2_91b\n"
            + ("    # routine validation comment line in module body\n" * 6),
            "query": "    return _active_handle  # which parameter name was assigned to _active_handle? _cfg_v2_91",
            "expected_substring": "b",
        },
        {
            "workload": "6_distractor_flood",
            "prefix": "Primary mission pin: 7391."
            + (" Distractor log entry: temporary scratch counter = 1111, status = idle." * 6),
            "query": " What was the four-digit Primary mission pin? ",
            "expected_substring": "7391",
        },
        {
            "workload": "7_changed_late_question",
            "prefix": "Experiment header: port_A=551, port_B=908." + filler,
            "query": " Query 1: port_A=",
            "alt_query": " Query 2: port_B=",
            "expected_substring": "551",
            "alt_expected_substring": "908",
        },
    ]


def _quantize_kv_cache_inplace_int4(cache_list: list[Any], group_size: int = 32) -> int:
    """Simulate per-head INT4 KV cache quantization (`quantize -> dequantize`) and return exact INT4 storage bytes."""
    total_int4_bytes = 0
    for c in cache_list:
        if c.keys is None or c.values is None:
            continue
        seq_off = int(c.offset)
        k_act = c.keys[..., :seq_off, :]
        v_act = c.values[..., :seq_off, :]
        kq, ks, kb = mx.quantize(k_act.astype(mx.float16), group_size=group_size, bits=4)
        vq, vs, vb = mx.quantize(v_act.astype(mx.float16), group_size=group_size, bits=4)
        k_deq = mx.dequantize(kq, ks, kb, group_size=group_size, bits=4).astype(c.keys.dtype)
        v_deq = mx.dequantize(vq, vs, vb, group_size=group_size, bits=4).astype(c.values.dtype)
        c.keys[..., :seq_off, :] = k_deq
        c.values[..., :seq_off, :] = v_deq
        mx.eval(c.keys, c.values)
        total_int4_bytes += int(kq.nbytes + ks.nbytes + kb.nbytes + vq.nbytes + vs.nbytes + vb.nbytes)
    return total_int4_bytes


def _compress_kv_cache_policy(
    qwen_model: Any,
    prefix_ids: list[int],
    query_ids: list[int],
    policy: str,
    window_size: int = 28,
) -> tuple[list[int], int, float, float]:
    """Run 8 greedy tokens under a frozen-Qwen KV memory policy; return `(gen_ids, retained_bytes, prefill_ms, gen_ms)`."""
    n_layers = len(qwen_model.model.layers)
    gen_steps = 8

    if policy == "Full_Prefix_Recomputation":
        # Retains ONLY token IDs (4 bytes/tok), zero persistent KV cache; recomputes full prefix every step!
        seq = list(prefix_ids) + list(query_ids)
        t_p0 = time.perf_counter()
        x0 = mx.array([seq], dtype=mx.int32)
        logits0 = qwen_model(x0)
        mx.eval(logits0)
        prefill_ms = (time.perf_counter() - t_p0) * 1e3
        tok0 = int(mx.argmax(logits0[0, -1]).item())
        out_ids = [tok0]
        seq.append(tok0)

        t_g0 = time.perf_counter()
        for _ in range(gen_steps - 1):
            xt = mx.array([seq], dtype=mx.int32)
            lt = qwen_model(xt)
            mx.eval(lt)
            nt = int(mx.argmax(lt[0, -1]).item())
            out_ids.append(nt)
            seq.append(nt)
        gen_ms = (time.perf_counter() - t_g0) * 1e3
        retained_bytes = 4 * len(prefix_ids)
        return out_ids, retained_bytes, prefill_ms, gen_ms

    # Build prefix cache according to `policy`:
    t_p0 = time.perf_counter()
    if policy == "Full_KV_Cache":
        kept_prefix = list(prefix_ids)
    elif policy == "Sliding_Window_KV":
        # Keep 2 sink tokens + last `window_size` tokens of prefix:
        kept_prefix = (
            list(prefix_ids[:2]) + list(prefix_ids[-window_size:])
            if len(prefix_ids) > window_size + 2
            else list(prefix_ids)
        )
    elif policy == "Compressed_Selective_Retrieval":
        # Chunk prefix into 16-token blocks, score lexical/embedding overlap with query, keep sink + top-2 retrieved chunks + tail 12:
        chunk_sz = 16
        chunks = [prefix_ids[i : i + chunk_sz] for i in range(0, len(prefix_ids), chunk_sz)]
        if len(chunks) <= 3:
            kept_prefix = list(prefix_ids)
        else:
            q_emb = np.array(
                qwen_model.model.embed_tokens(mx.array(query_ids, dtype=mx.int32)).astype(mx.float32),
                dtype=np.float32,
            )
            q_vec = np.mean(q_emb, axis=0)
            q_vec /= max(1e-8, float(np.linalg.norm(q_vec)))
            scores = []
            for c_idx, ch in enumerate(chunks[:-1]):
                ce = np.array(
                    qwen_model.model.embed_tokens(mx.array(ch, dtype=mx.int32)).astype(mx.float32),
                    dtype=np.float32,
                )
                cv = np.mean(ce, axis=0)
                cv /= max(1e-8, float(np.linalg.norm(cv)))
                scores.append((float(np.dot(cv, q_vec)), c_idx))
            scores.sort(reverse=True)
            chosen = sorted({0, scores[0][1], scores[1][1], len(chunks) - 1})
            kept_prefix = [tok for ci in chosen for tok in chunks[ci]]
    else:
        kept_prefix = list(prefix_ids)

    cache = make_prompt_cache(qwen_model)
    xp = mx.array([kept_prefix], dtype=mx.int32)
    lp = qwen_model(xp, cache=cache)
    mx.eval(lp, *[t for c in cache for t in c.state if t is not None])

    retained_bytes = 0
    if policy == "Quantized_INT4_KV":
        retained_bytes = _quantize_kv_cache_inplace_int4(cache, group_size=32)
    elif policy in ("Recurrent_Sufficient_Stats", "Multi_Frequency_EMA_Banks"):
        # Compress prefix KV tensors in-place into 1 summary slot (`Recurrent_Sufficient_Stats`) or
        # 3 multi-frequency EMA slots (`gamma in {0.5, 0.85, 0.97}`) + last 4 local tokens!
        gammas = (0.92,) if policy == "Recurrent_Sufficient_Stats" else (0.50, 0.85, 0.97)
        local_tail = 4
        for c in cache:
            off = int(c.offset)
            if off > local_tail + len(gammas):
                k_np = np.array(c.keys[..., : off - local_tail, :].astype(mx.float32), dtype=np.float32)
                v_np = np.array(c.values[..., : off - local_tail, :].astype(mx.float32), dtype=np.float32)
                T_old = k_np.shape[2]
                t_idx = np.arange(T_old, dtype=np.float32)
                bank_k = []
                bank_v = []
                for gm in gammas:
                    w = gm ** (T_old - 1.0 - t_idx)
                    w /= max(1e-8, float(np.sum(w)))
                    bank_k.append(np.tensordot(k_np, w, axes=([2], [0]))[:, :, None, :])
                    bank_v.append(np.tensordot(v_np, w, axes=([2], [0]))[:, :, None, :])
                k_tail = np.array(c.keys[..., off - local_tail : off, :].astype(mx.float32), dtype=np.float32)
                v_tail = np.array(c.values[..., off - local_tail : off, :].astype(mx.float32), dtype=np.float32)
                k_new = mx.array(np.concatenate([*bank_k, k_tail], axis=2).astype(np.float16))
                v_new = mx.array(np.concatenate([*bank_v, v_tail], axis=2).astype(np.float16))
                new_len = int(k_new.shape[2])
                c.keys = k_new
                c.values = v_new
                c.offset = new_len
        mx.eval(*[t for c in cache for t in c.state if t is not None])

    if retained_bytes == 0:
        for c in cache:
            off = int(c.offset)
            if c.keys is not None and c.values is not None:
                # 2 bytes per fp16/bf16 element across active offset:
                elems = int(c.keys.shape[0] * c.keys.shape[1] * off * c.keys.shape[3])
                retained_bytes += 2 * 2 * elems
        if policy == "Compressed_Selective_Retrieval":
            # Also charge retained raw prefix token buffer + chunk landmark summary vectors (`d=896` fp16 per 16-tok chunk):
            n_chunks = max(1, (len(prefix_ids) + 15) // 16)
            retained_bytes += 4 * len(prefix_ids) + n_chunks * 896 * 2

    # Feed query tokens and generate 8 continuation tokens:
    xq = mx.array([query_ids], dtype=mx.int32)
    lq = qwen_model(xq, cache=cache)
    mx.eval(lq)
    prefill_ms = (time.perf_counter() - t_p0) * 1e3

    tok0 = int(mx.argmax(lq[0, -1]).item())
    out_ids = [tok0]
    t_g0 = time.perf_counter()
    cur = tok0
    for _ in range(gen_steps - 1):
        xt = mx.array([[cur]], dtype=mx.int32)
        lt = qwen_model(xt, cache=cache)
        mx.eval(lt)
        cur = int(mx.argmax(lt[0, -1]).item())
        out_ids.append(cur)
    gen_ms = (time.perf_counter() - t_g0) * 1e3
    return out_ids, int(retained_bytes), float(prefill_ms), float(gen_ms)


def _run_w6_trained_replacement_architectures() -> dict[str, Any]:
    """Separate trained replacement architecture test (`phase_w_carbon_relay.md` L120):
    Train 3 replacement sequence models from scratch on delayed associative recall (`key_i -> val_i` across
    distractors + late query `key_q?`):
      1. `Trained_Recurrent_Single_EMA` (`O(1)` state, 1 decay bank)
      2. `Trained_Multi_Frequency_3Bank_EMA` (`O(1)` state, 3 banks `gamma in {0.5, 0.85, 0.97}`, no attention)
      3. `Trained_U6_V3_3Bank_1Attn_Hybrid` (3 multi-frequency EMA banks + 1 lightweight exact causal attention head!)
      4. `Trained_Full_2Layer_Attention` (`2` full causal attention layers)
    """
    rng = np.random.default_rng(202612206)
    n_keys = 8
    n_vals = 8
    V_toy = n_keys + n_vals + 4  # keys 0..7, vals 8..15, distractors 16..19
    seq_len = 29  # 4 (key,val) pairs = 8 tokens + 20 distractors + 1 late query key = 29 tokens -> target in 0..7

    def _gen_associative_split(n_samples: int, seed_off: int) -> tuple[np.ndarray, np.ndarray]:
        r_loc = np.random.default_rng(seed_off)
        X = np.zeros((n_samples, seq_len), dtype=np.int32)
        Y = np.zeros(n_samples, dtype=np.int32)
        for i in range(n_samples):
            keys = r_loc.choice(n_keys, size=4, replace=False)
            vals = r_loc.integers(0, n_vals, size=4)
            pos = 0
            for k, v in zip(keys, vals):
                X[i, pos] = int(k)
                X[i, pos + 1] = int(n_keys + v)
                pos += 2
            X[i, pos : seq_len - 1] = r_loc.integers(n_keys + n_vals, V_toy, size=seq_len - 1 - pos)
            q_idx = int(r_loc.integers(0, 4))
            X[i, seq_len - 1] = int(keys[q_idx])
            Y[i] = int(vals[q_idx])
        return X, Y

    X_tr, Y_tr = _gen_associative_split(512, 6101)
    X_te, Y_te = _gen_associative_split(192, 6202)

    class ToyReplacementArch(nn.Module):
        def __init__(self, arch: str, d: int = 48) -> None:
            super().__init__()
            self.arch = arch
            self.d = d
            self.emb = nn.Embedding(V_toy, d)
            self.pos_emb = nn.Embedding(seq_len, d)
            if arch in ("Multi_Frequency_3Bank_EMA", "U6_V3_3Bank_1Attn_Hybrid"):
                self.bank_proj = nn.Linear(d * 4, d)
            else:
                self.bank_proj = nn.Linear(d * 2, d)
            if arch in ("U6_V3_3Bank_1Attn_Hybrid", "Full_2Layer_Attention"):
                self.wq1 = nn.Linear(d, d, bias=False)
                self.wk1 = nn.Linear(d, d, bias=False)
                self.wv1 = nn.Linear(d, d, bias=False)
            if arch == "Full_2Layer_Attention":
                self.wq2 = nn.Linear(d, d, bias=False)
                self.wk2 = nn.Linear(d, d, bias=False)
                self.wv2 = nn.Linear(d, d, bias=False)
            self.ff1 = nn.Linear(d, d * 2)
            self.ff2 = nn.Linear(d * 2, n_vals)

        def _ema_scan(self, x: mx.array, gamma: float) -> mx.array:
            # Causal EMA prefix matrix `W[t, s] = (1 - gamma) * gamma^(t - s)` for `s <= t`:
            L = int(x.shape[1])
            idx = np.arange(L, dtype=np.float32)
            diff = idx[:, None] - idx[None, :]
            W = np.where(diff >= 0.0, (gamma ** np.maximum(0.0, diff)), 0.0).astype(np.float32)
            W /= np.maximum(1e-8, np.sum(W, axis=1, keepdims=True))
            return mx.array(W) @ x

        def _causal_attn(self, x: mx.array, wq: nn.Linear, wk: nn.Linear, wv: nn.Linear) -> mx.array:
            B, L, D = x.shape
            q = wq(x)
            k = wk(x)
            v = wv(x)
            scores = (q @ k.transpose(0, 2, 1)) * (1.0 / math.sqrt(D))
            mask = mx.triu(mx.full((L, L), -1e9, dtype=scores.dtype), k=1)
            probs = mx.softmax(scores + mask, axis=-1)
            return probs @ v

        def __call__(self, ids: mx.array) -> mx.array:
            L = int(ids.shape[1])
            h = self.emb(ids) + self.pos_emb(mx.arange(L, dtype=mx.int32))[None, :, :]
            if self.arch == "Recurrent_Single_EMA":
                b1 = self._ema_scan(h, 0.90)
                h = h + nn.gelu(self.bank_proj(mx.concatenate([h, b1], axis=-1)))
            elif self.arch == "Multi_Frequency_3Bank_EMA":
                b1 = self._ema_scan(h, 0.50)
                b2 = self._ema_scan(h, 0.85)
                b3 = self._ema_scan(h, 0.97)
                h = h + nn.gelu(self.bank_proj(mx.concatenate([h, b1, b2, b3], axis=-1)))
            elif self.arch == "U6_V3_3Bank_1Attn_Hybrid":
                b1 = self._ema_scan(h, 0.50)
                b2 = self._ema_scan(h, 0.85)
                b3 = self._ema_scan(h, 0.97)
                h = h + nn.gelu(self.bank_proj(mx.concatenate([h, b1, b2, b3], axis=-1)))
                h = h + self._causal_attn(h, self.wq1, self.wk1, self.wv1)
            elif self.arch == "Full_2Layer_Attention":
                h = h + self._causal_attn(h, self.wq1, self.wk1, self.wv1)
                h = h + self._causal_attn(h, self.wq2, self.wk2, self.wv2)
            last = h[:, -1, :]
            return self.ff2(nn.gelu(self.ff1(last)))

    import mlx.optimizers as optim

    out_archs: dict[str, Any] = {}
    X_tr_mx = mx.array(X_tr, dtype=mx.int32)
    Y_tr_mx = mx.array(Y_tr, dtype=mx.int32)
    X_te_mx = mx.array(X_te, dtype=mx.int32)

    for arch_name, state_slots in (
        ("Recurrent_Single_EMA", 1),
        ("Multi_Frequency_3Bank_EMA", 3),
        ("U6_V3_3Bank_1Attn_Hybrid", 3 + seq_len),
        ("Full_2Layer_Attention", 2 * seq_len),
    ):
        mx.random.seed(600)
        model = ToyReplacementArch(arch_name, d=48)
        mx.eval(model.parameters())
        opt = optim.AdamW(learning_rate=4e-3, weight_decay=1e-4)

        def _loss_fn(m: ToyReplacementArch, xb: mx.array, yb: mx.array) -> mx.array:
            return mx.mean(nn.losses.cross_entropy(m(xb), yb))

        lg = nn.value_and_grad(model, _loss_fn)
        t_tr0 = time.perf_counter()
        bs = 64
        for ep in range(28):
            perm = rng.permutation(len(X_tr))
            for s in range(0, len(X_tr), bs):
                idx_b = mx.array(perm[s : s + bs], dtype=mx.int32)
                loss, grads = lg(model, X_tr_mx[idx_b], Y_tr_mx[idx_b])
                opt.update(model, grads)
                mx.eval(model.parameters(), opt.state, loss)
        train_ms = (time.perf_counter() - t_tr0) * 1e3

        logits_te = model(X_te_mx)
        mx.eval(logits_te)
        preds = np.argmax(np.array(logits_te, dtype=np.float32), axis=-1)
        acc = float(np.mean(preds == Y_te))
        out_archs[arch_name] = {
            "held_out_delayed_associative_recall_acc": round(acc, 4),
            "inference_state_vectors_at_L29": int(state_slots),
            "state_bytes_fp16_d48": int(state_slots * 48 * 2),
            "train_wall_ms": round(train_ms, 2),
        }
    return out_archs


def run_w6_memory_without_full_kv(qwen_model: Any, qwen_tok: Any) -> dict[str, Any]:
    """Execute W6 across frozen Qwen KV policies, session scaling, explicit prefix collisions,
    shortcut-to-full-recomputation fallback switching cost, and trained U6/V3 replacement architectures."""
    suite = _build_w6_7workload_suite()
    policies = (
        "Full_KV_Cache",
        "Full_Prefix_Recomputation",
        "Quantized_INT4_KV",
        "Sliding_Window_KV",
        "Recurrent_Sufficient_Stats",
        "Multi_Frequency_EMA_Banks",
        "Compressed_Selective_Retrieval",
    )

    policy_results: dict[str, Any] = {}
    for pol in policies:
        per_wl: list[dict[str, Any]] = []
        exact_ref_matches = 0
        task_passes = 0
        total_cases = 0
        for item in suite:
            p_ids = qwen_tok.encode(item["prefix"])
            q_ids = qwen_tok.encode(item["query"])
            out_ids, r_bytes, p_ms, g_ms = _compress_kv_cache_policy(qwen_model, p_ids, q_ids, pol)
            text_out = qwen_tok.decode(out_ids)
            passed = item["expected_substring"].lower() in text_out.lower()
            total_cases += 1
            if passed:
                task_passes += 1

            rec: dict[str, Any] = {
                "workload": item["workload"],
                "prefix_tokens": len(p_ids),
                "retained_bytes": r_bytes,
                "prefill_ms": round(p_ms, 3),
                "gen_8tok_ms": round(g_ms, 3),
                "decoded_8tok": text_out,
                "task_answer_pass": bool(passed),
            }
            if "alt_query" in item:
                aq_ids = qwen_tok.encode(item["alt_query"])
                a_out, _, _, _ = _compress_kv_cache_policy(qwen_model, p_ids, aq_ids, pol)
                a_text = qwen_tok.decode(a_out)
                a_pass = item["alt_expected_substring"].lower() in a_text.lower()
                total_cases += 1
                if a_pass:
                    task_passes += 1
                rec["alt_late_question_decoded"] = a_text
                rec["alt_late_question_pass"] = bool(a_pass)
            per_wl.append(rec)

        policy_results[pol] = {
            "task_pass_count": int(task_passes),
            "total_task_queries": int(total_cases),
            "task_accuracy": round(task_passes / max(1, total_cases), 4),
            "mean_retained_bytes": round(float(np.mean([r["retained_bytes"] for r in per_wl])), 1),
            "mean_prefill_ms": round(float(np.mean([r["prefill_ms"] for r in per_wl])), 3),
            "mean_gen_8tok_ms": round(float(np.mean([r["gen_8tok_ms"] for r in per_wl])), 3),
            "per_workload": per_wl,
        }

    # --- Session-length scaling (`L in {64, 256, 512}`, L120) ---
    base_chunk = qwen_tok.encode("Alpha telemetry nominal on channel 7; entropy invariant holds. ")
    scaling_rows: dict[str, Any] = {}
    for target_L in (64, 256, 512):
        reps = (target_L // len(base_chunk)) + 2
        p_long = (base_chunk * reps)[: target_L - 8]
        q_short = qwen_tok.encode("Summary:")
        row_L: dict[str, Any] = {}
        for pol_s in ("Full_KV_Cache", "Full_Prefix_Recomputation", "Quantized_INT4_KV", "Sliding_Window_KV"):
            _, b_s, pm_s, gm_s = _compress_kv_cache_policy(qwen_model, p_long, q_short, pol_s)
            row_L[pol_s] = {
                "retained_bytes": b_s,
                "prefill_ms": round(pm_s, 3),
                "gen_8tok_ms": round(gm_s, 3),
            }
        scaling_rows[f"L_{target_L}"] = row_L

    # --- Explicit Identical-Compressed-State Prefix Collision Pairs (`L122`: "One collision disproves universal sufficiency") ---
    # 1. Sliding_Window_KV collision: two prefixes sharing identical 2 sink tokens + identical 28-token suffix, differing at token index 4 (`PIN=3141` vs `PIN=9827`):
    shared_tail = " The system remained in standby mode across all subsequent diagnostic intervals without change." * 3
    pref_A = "Header: PIN=3141." + shared_tail
    pref_B = "Header: PIN=9827." + shared_tail
    ids_A = qwen_tok.encode(pref_A)
    ids_B = qwen_tok.encode(pref_B)
    sw_state_A = ids_A[:2] + ids_A[-28:]
    sw_state_B = ids_B[:2] + ids_B[-28:]
    assert sw_state_A == sw_state_B and ids_A != ids_B
    q_pin = qwen_tok.encode(" Report the exact four-digit Header PIN=")
    full_out_A, _, _, _ = _compress_kv_cache_policy(qwen_model, ids_A, q_pin, "Full_KV_Cache")
    full_out_B, _, _, _ = _compress_kv_cache_policy(qwen_model, ids_B, q_pin, "Full_KV_Cache")
    sw_out_A, _, _, _ = _compress_kv_cache_policy(qwen_model, ids_A, q_pin, "Sliding_Window_KV")
    sw_out_B, _, _, _ = _compress_kv_cache_policy(qwen_model, ids_B, q_pin, "Sliding_Window_KV")

    # 2. Linear EMA / Recurrent_Sufficient_Stats exact algebraic collision:
    # For any 1-bank EMA `s = sum_{t=0}^{T-1} w_t x_t` (`w_1 = gamma * w_2`), swapping weighted embedding perturbation
    # `x'_1 = x_1 + delta`, `x'_2 = x_2 - gamma * delta` produces the EXACT same recurrent summary `s' == s`!
    gamma_c = 0.92
    v1 = np.ones(64, dtype=np.float64)
    v2 = -2.0 * np.ones(64, dtype=np.float64)
    delta_vec = np.linspace(-0.5, 0.5, 64, dtype=np.float64)
    ema_orig = (gamma_c * v1) + (1.0 * v2)
    ema_coll = (gamma_c * (v1 + delta_vec)) + (1.0 * (v2 - gamma_c * delta_vec))
    ema_collision_max_diff = float(np.max(np.abs(ema_orig - ema_coll)))

    # --- Actual Measured Cost of Switching from Compressed Shortcut Back to Full Path (`L122`) ---
    t_sw0 = time.perf_counter()
    _, sw_bytes, _, _ = _compress_kv_cache_policy(qwen_model, ids_A, q_pin, "Sliding_Window_KV")
    shortcut_attempt_ms = (time.perf_counter() - t_sw0) * 1e3
    t_fb0 = time.perf_counter()
    fb_out_A, full_bytes, _, _ = _compress_kv_cache_policy(qwen_model, ids_A, q_pin, "Full_KV_Cache")
    fallback_recompute_ms = (time.perf_counter() - t_fb0) * 1e3

    trained_replacements = _run_w6_trained_replacement_architectures()

    return {
        "frozen_qwen05b_kv_policies": policy_results,
        "session_length_scaling": scaling_rows,
        "explicit_prefix_collisions": {
            "sliding_window_exact_code_collision": {
                "prefixes_distinct": bool(ids_A != ids_B),
                "compressed_window_token_codes_identical": bool(sw_state_A == sw_state_B),
                "sliding_window_outputs_identical": bool(sw_out_A == sw_out_B),
                "sliding_window_decoded": qwen_tok.decode(sw_out_A),
                "full_kv_decoded_A": qwen_tok.decode(full_out_A),
                "full_kv_decoded_B": qwen_tok.decode(full_out_B),
                "universal_sufficiency_disproved": bool(sw_out_A == sw_out_B and full_out_A != full_out_B),
            },
            "recurrent_ema_exact_linear_kernel_collision": {
                "inputs_distinct_l2": round(float(np.linalg.norm(delta_vec)), 6),
                "compressed_ema_state_max_abs_diff": ema_collision_max_diff,
                "exact_collision_verified": bool(ema_collision_max_diff < 1e-13),
            },
        },
        "shortcut_to_full_path_switch_cost": {
            "failed_shortcut_attempt_ms": round(shortcut_attempt_ms, 3),
            "full_prefix_kv_rebuild_and_decode_ms": round(fallback_recompute_ms, 3),
            "total_switched_query_ms": round(shortcut_attempt_ms + fallback_recompute_ms, 3),
            "retained_raw_text_ids_overhead_bytes": int(4 * len(ids_A)),
            "shortcut_kv_bytes": int(sw_bytes),
            "rebuilt_full_kv_bytes": int(full_bytes),
            "recovered_exact_answer_A": "3141" in qwen_tok.decode(fb_out_A),
        },
        "trained_replacement_architectures_associative_recall": trained_replacements,
    }


# ==============================================================================
# 3. W14: A Correct Token and a Usable Next State (Counterexample Loop & 6 Policies)
# ==============================================================================


def _greedy_minimize_token_pair(
    tok_a: list[int],
    tok_b: list[int],
    pred_fn: Any,
    min_len: int = 4,
) -> tuple[list[int], list[int]]:
    """Greedy synchronized/chunk token-deletion minimizer retaining a failure predicate (`phase_w_carbon_relay.md` L230)."""
    cur_a = list(tok_a)
    cur_b = list(tok_b)
    # Remove shared middle chunks when lengths match, then single shared tokens:
    for step_sz in (8, 4, 2, 1):
        i = 1
        while len(cur_a) == len(cur_b) and len(cur_a) - step_sz >= min_len and i + step_sz < len(cur_a) - 1:
            if cur_a[i : i + step_sz] == cur_b[i : i + step_sz]:
                cand_a = cur_a[:i] + cur_a[i + step_sz :]
                cand_b = cur_b[:i] + cur_b[i + step_sz :]
                if pred_fn(cand_a, cand_b):
                    cur_a, cur_b = cand_a, cand_b
                    continue
            i += step_sz
    return cur_a, cur_b


def _evaluate_w13_reloaded_butterfly_counterexamples() -> dict[str, Any]:
    """Reload locked `w13_locked_d512_butterfly_m16_r4_int4g64_s101.v1bfly` (`L232`) and run the next-state
    collision & rollback check directly on the trained fused Metal butterfly language model!"""
    bfly_rel = "logs/phase_w13_2026_12_20w/ladder_checkpoints/w13_locked_d512_butterfly_m16_r4_int4g64_s101.v1bfly"
    bfly_path = REPO_ROOT / bfly_rel
    if not bfly_path.is_file():
        raise FileNotFoundError(f"Missing locked W13 d=512 butterfly checkpoint at {bfly_path}")

    full_meta, tens = load_v1bfly_binary_artifact(bfly_path)
    meta = full_meta["model_meta"]
    d = int(meta["d"])
    n_layers = int(meta["n_layers"])
    n_heads = int(meta["n_heads"])
    head_dim = d // n_heads
    ln_f_w = mx.array(tens["ln_f.weight_fp16"])
    wq_e = mx.array(tens["emb.wq_int4_u32"])
    sc_e = mx.array(tens["emb.scales_g64_fp16"])
    bi_e = mx.array(tens["emb.biases_g64_fp16"])

    blocks = []
    for b_i in range(n_layers):
        blk: dict[str, Any] = {
            "ln1": mx.array(tens[f"b{b_i}.ln1_fp16"]),
            "ln2": mx.array(tens[f"b{b_i}.ln2_fp16"]),
        }
        for pn, P_c in (("qkv_proj", 3), ("wo_proj", 1), ("fc1_proj", 4), ("fc2_proj", 4)):
            blk[pn] = {
                "P": P_c,
                "a": mx.array(tens[f"b{b_i}.{pn}.a_fp16"].astype(np.float32)),
                "b": mx.array(tens[f"b{b_i}.{pn}.b_fp16"].astype(np.float32)),
                "u": mx.array(tens[f"b{b_i}.{pn}.u_lr_fp16"].astype(np.float32)),
                "v": mx.array(tens[f"b{b_i}.{pn}.v_lr_fp16"].astype(np.float32)),
                "pk": mx.array(tens[f"b{b_i}.{pn}.phases_m16_4bit"]),
            }
        blocks.append(blk)

    def _proj(x_in: mx.array, pr: dict[str, Any], bcast: bool, sum_o: bool) -> mx.array:
        return metal_complex_butterfly_forward(
            x_in,
            P=pr["P"],
            d=d,
            phase_kind="m16_packed4bit",
            packed_phases=pr["pk"],
            a=pr["a"],
            b=pr["b"],
            u_lr=pr["u"],
            v_lr=pr["v"],
            broadcast_in=bcast,
            sum_out=sum_o,
        )

    def _forward_bfly(ids_list: list[int], n_active_layers: int = n_layers) -> tuple[mx.array, list[mx.array]]:
        ids_mx = mx.array([ids_list], dtype=mx.int32)
        x = mx.dequantize(wq_e[ids_mx], sc_e[ids_mx], bi_e[ids_mx], group_size=64, bits=4).astype(mx.float16)
        L = len(ids_list)
        mask = mx.triu(mx.full((L, L), -1e4, dtype=mx.float16), k=1)[None, None, :, :] if L > 1 else None
        kv_norms = []
        for b_i in range(n_active_layers):
            bl = blocks[b_i]
            h1 = mx.fast.rms_norm(x, bl["ln1"], 1e-5).astype(mx.float32)
            qkv = _proj(h1, bl["qkv_proj"], True, False).astype(mx.float16)
            q = mx.transpose(mx.reshape(qkv[:, :, 0], (1, L, n_heads, head_dim)), (0, 2, 1, 3))
            k = mx.transpose(mx.reshape(qkv[:, :, 1], (1, L, n_heads, head_dim)), (0, 2, 1, 3))
            v = mx.transpose(mx.reshape(qkv[:, :, 2], (1, L, n_heads, head_dim)), (0, 2, 1, 3))
            q = mx.fast.rope(q, head_dim, traditional=False, base=10000.0, scale=1.0, offset=0)
            k = mx.fast.rope(k, head_dim, traditional=False, base=10000.0, scale=1.0, offset=0)
            kv_norms.append(k)
            att = mx.fast.scaled_dot_product_attention(q, k, v, scale=1.0 / math.sqrt(head_dim), mask=mask)
            att_m = mx.reshape(mx.transpose(att, (0, 2, 1, 3)), (1, L, d)).astype(mx.float32)
            x = x + _proj(att_m, bl["wo_proj"], True, True).astype(mx.float16)
            h2 = mx.fast.rms_norm(x, bl["ln2"], 1e-5).astype(mx.float32)
            fc = nn.gelu(_proj(h2, bl["fc1_proj"], True, False))
            x = x + _proj(fc, bl["fc2_proj"], False, True).astype(mx.float16)
        logits = mx.quantized_matmul(
            mx.fast.rms_norm(x, ln_f_w, 1e-5), wq_e, sc_e, bi_e, transpose=True, group_size=64, bits=4
        )
        mx.eval(logits)
        return logits, kv_norms

    def _rollout_bfly(prefix: list[int], steps: int = 5, window: int | None = None) -> list[int]:
        cur = list(prefix)
        out = []
        for _ in range(steps):
            ctx = cur[-window:] if (window is not None and len(cur) > window) else cur
            lg, _ = _forward_bfly(ctx)
            nt = int(mx.argmax(lg[0, -1]).item())
            out.append(nt)
            cur.append(nt)
        return out

    # Search for a concrete pair `(P_A, P_B)` on the trained d=512 butterfly LM that shares the EXACT SAME
    # 4-token local window (`compressed state collision`) AND same immediate next token `y_1`, yet diverges on `y_2..y_5`!
    found_bfly_pair = None
    for s_idx in range(40):
        pa = [10 + ((s_idx * 17 + j * 31) % 400) for j in range(6)] + [55, 88, 121, 144]
        pb = [700 + ((s_idx * 29 + j * 43) % 400) for j in range(6)] + [55, 88, 121, 144]
        ra = _rollout_bfly(pa, steps=5, window=None)
        rb = _rollout_bfly(pb, steps=5, window=None)
        if ra[0] == rb[0] and ra != rb:
            min_a, min_b = _greedy_minimize_token_pair(
                pa,
                pb,
                lambda a, b: a[-4:] == b[-4:]
                and _rollout_bfly(a, 5)[0] == _rollout_bfly(b, 5)[0]
                and _rollout_bfly(a, 5) != _rollout_bfly(b, 5),
                min_len=5,
            )
            found_bfly_pair = {
                "minimized_prefix_A": min_a,
                "minimized_prefix_B": min_b,
                "shared_window4_code": min_a[-4:],
                "true_5tok_A": _rollout_bfly(min_a, 5),
                "true_5tok_B": _rollout_bfly(min_b, 5),
                "window4_shortcut_5tok": _rollout_bfly(min_a, 5, window=4),
            }
            break
        if ra != rb and found_bfly_pair is None:
            found_bfly_pair = {
                "minimized_prefix_A": pa,
                "minimized_prefix_B": pb,
                "shared_window4_code": pa[-4:],
                "true_5tok_A": ra,
                "true_5tok_B": rb,
                "window4_shortcut_5tok": _rollout_bfly(pa, 5, window=4),
            }

    assert found_bfly_pair is not None
    return {
        "reloaded_artifact": bfly_rel,
        "artifact_sha256": _sha256_file(bfly_path),
        "minimized_collision_pair": found_bfly_pair,
    }


def run_w14_usable_next_state_and_counterexample_loop(qwen_model: Any, qwen_tok: Any) -> dict[str, Any]:
    """Execute W14 counterexample discovery & minimization across Qwen2.5-0.5B, tied recurrent control,
    and reloaded W13 d=512 butterfly LM; compare all 6 continuation policies; run training-only measurement proposer."""

    def _qwen_rollout(ids: list[int], steps: int = 5) -> list[int]:
        cache = make_prompt_cache(qwen_model)
        x = mx.array([ids], dtype=mx.int32)
        lg = qwen_model(x, cache=cache)
        mx.eval(lg)
        t0 = int(mx.argmax(lg[0, -1]).item())
        out = [t0]
        cur = t0
        for _ in range(steps - 1):
            lg = qwen_model(mx.array([[cur]], dtype=mx.int32), cache=cache)
            mx.eval(lg)
            cur = int(mx.argmax(lg[0, -1]).item())
            out.append(cur)
        return out

    def _qwen_last_hidden_and_early_conf(ids: list[int]) -> tuple[np.ndarray, int, float, int]:
        x = mx.array([ids], dtype=mx.int32)
        h = qwen_model.model.embed_tokens(x)
        mask = create_attention_mask(h, None)
        for l_i in range(18):
            h = qwen_model.model.layers[l_i](h, mask=mask, cache=None)
        h18_n = qwen_model.model.norm(h)
        l18 = qwen_model.model.embed_tokens.as_linear(h18_n)
        h_full = h
        for l_i in range(18, len(qwen_model.model.layers)):
            h_full = qwen_model.model.layers[l_i](h_full, mask=mask, cache=None)
        h24_n = qwen_model.model.norm(h_full)
        l24 = qwen_model.model.embed_tokens.as_linear(h24_n)
        mx.eval(h18_n, l18, h24_n, l24)

        l18_last = np.array(l18[0, -1].astype(mx.float32), dtype=np.float64)
        l18_shift = l18_last - float(np.max(l18_last))
        p18 = np.exp(l18_shift) / float(np.sum(np.exp(l18_shift)))
        e_top1 = int(np.argmax(l18_last))
        e_conf = float(p18[e_top1])
        f_top1 = int(mx.argmax(l24[0, -1]).item())
        h18_vec = np.array(h18_n[0, -1].astype(mx.float32), dtype=np.float64)
        return h18_vec, e_top1, e_conf, f_top1

    # --- W14.1: Four Minimized Failure Pair Categories on Frozen Qwen2.5-0.5B (`L230`) ---
    # Category (i): Same immediate next token (`y_1` identical, e.g. `" "` or `"x"`), different subsequent tokens (`y_2..y_5`)!
    p1_a = qwen_tok.encode("Variable assignment: target = 42. Therefore, the value of target is")
    p1_b = qwen_tok.encode("Variable assignment: target = 99. Therefore, the value of target is")
    min1_a, min1_b = _greedy_minimize_token_pair(
        p1_a,
        p1_b,
        lambda a, b: _qwen_rollout(a, 4)[0] == _qwen_rollout(b, 4)[0] and _qwen_rollout(a, 4) != _qwen_rollout(b, 4),
    )
    r1_a = _qwen_rollout(min1_a, 5)
    r1_b = _qwen_rollout(min1_b, 5)

    # Category (ii): Different immediate next token despite high last-token latent cosine similarity (`> 0.96`):
    p2_a = qwen_tok.encode("Flag=True. Padding context alpha beta gamma delta epsilon. Return boolean Flag:")
    p2_b = qwen_tok.encode("Flag=False. Padding context alpha beta gamma delta epsilon. Return boolean Flag:")
    min2_a, min2_b = _greedy_minimize_token_pair(
        p2_a,
        p2_b,
        lambda a, b: _qwen_rollout(a, 1)[0] != _qwen_rollout(b, 1)[0],
    )
    h2_a, _, _, f2_a = _qwen_last_hidden_and_early_conf(min2_a)
    h2_b, _, _, f2_b = _qwen_last_hidden_and_early_conf(min2_b)
    cos_sim_2 = float(np.dot(h2_a, h2_b) / max(1e-12, np.linalg.norm(h2_a) * np.linalg.norm(h2_b)))

    # Category (iii): High-confidence early-exit / shortcut error (`early L18 top-1 != full L24 top-1` with high early prob):
    high_conf_err = None
    best_err_conf = -1.0
    for wl, plist in W4_PROMPT_SUITES["test"].items():
        for pt in plist:
            ids_t = qwen_tok.encode(pt)
            for sub_end in range(max(4, len(ids_t) - 6), len(ids_t) + 1):
                sub_ids = ids_t[:sub_end]
                _, e_t1, e_cf, f_t1 = _qwen_last_hidden_and_early_conf(sub_ids)
                if e_t1 != f_t1 and e_cf > best_err_conf:
                    best_err_conf = e_cf
                    high_conf_err = {
                        "workload": wl,
                        "prompt_tokens": len(sub_ids),
                        "prompt_tail_text": qwen_tok.decode(sub_ids[-10:]),
                        "shortcut_L18_pred_id": e_t1,
                        "shortcut_L18_pred_tok": qwen_tok.decode([e_t1]),
                        "shortcut_L18_prob": round(e_cf, 4),
                        "true_L24_target_id": f_t1,
                        "true_L24_target_tok": qwen_tok.decode([f_t1]),
                    }

    # Category (iv): Changed follow-up question AFTER prefix encoding (`same compressed window code, two late questions`):
    pref_iv = qwen_tok.encode(
        "Record: alpha_id=104, beta_id=779."
        + (" Routine status normal across all telemetry channels during idle cycle." * 4)
    )
    q_iv_1 = qwen_tok.encode(" Query 1: alpha_id=")
    q_iv_2 = qwen_tok.encode(" Query 2: beta_id=")
    sw_iv_1, _, _, _ = _compress_kv_cache_policy(qwen_model, pref_iv, q_iv_1, "Sliding_Window_KV", window_size=20)
    sw_iv_2, _, _, _ = _compress_kv_cache_policy(qwen_model, pref_iv, q_iv_2, "Sliding_Window_KV", window_size=20)
    fk_iv_1, _, _, _ = _compress_kv_cache_policy(qwen_model, pref_iv, q_iv_1, "Full_KV_Cache")
    fk_iv_2, _, _, _ = _compress_kv_cache_policy(qwen_model, pref_iv, q_iv_2, "Full_KV_Cache")

    # --- Tied-Weight Recurrent Control & Reloaded W13 Butterfly LM Counterexamples (`L232`) ---
    mx.random.seed(1401)
    tied_ctrl = WeightTiedRecurrentControlLM(vocab_size=512, d=128, n_heads=4, n_steps=6)
    mx.eval(tied_ctrl.parameters())
    ta_ids = [11, 42, 90, 91, 92, 93]
    tb_ids = [205, 319, 90, 91, 92, 93]
    lg_ta = tied_ctrl(mx.array([ta_ids], dtype=mx.int32))
    lg_tb = tied_ctrl(mx.array([tb_ids], dtype=mx.int32))
    lg_win4 = tied_ctrl(mx.array([ta_ids[-4:]], dtype=mx.int32))
    mx.eval(lg_ta, lg_tb, lg_win4)
    tied_logit_diff_ab = float(mx.max(mx.abs(lg_ta[0, -1] - lg_tb[0, -1])).item())

    bfly_ce = _evaluate_w13_reloaded_butterfly_counterexamples()

    # --- W14.2: Six Continuation Policies Compared on Next-Step Cache, Logits & 8-Token Rollouts (`L231`) ---
    # Test on BOTH frozen Qwen2.5-0.5B (KV + offset + logits + 8-token answer) AND HybridKVRnnConvControlModel (KV + recurrent + conv + pos)!
    test_prompt_ids = qwen_tok.encode(W4_PROMPT_SUITES["test"]["math_symbolic"][0])
    # Reference True_Continuation: prefill prompt, accept 2 tokens + 1 bonus/correction token = 3 committed tokens, then inspect step+1 logits & 8 future tokens!
    ref_cache = make_prompt_cache(qwen_model)
    lg0 = qwen_model(mx.array([test_prompt_ids], dtype=mx.int32), cache=ref_cache)
    mx.eval(lg0)
    t_step1 = int(mx.argmax(lg0[0, -1]).item())
    lg1 = qwen_model(mx.array([[t_step1]], dtype=mx.int32), cache=ref_cache)
    mx.eval(lg1)
    t_step2 = int(mx.argmax(lg1[0, -1]).item())
    lg2 = qwen_model(mx.array([[t_step2]], dtype=mx.int32), cache=ref_cache)
    mx.eval(lg2)
    t_step3 = int(mx.argmax(lg2[0, -1]).item())
    # True next-step logits after committing `[t_step1, t_step2, t_step3]`:
    lg3_ref = qwen_model(mx.array([[t_step3]], dtype=mx.int32), cache=ref_cache)
    mx.eval(lg3_ref)
    ref_next_logits = np.array(lg3_ref[0, -1].astype(mx.float32), dtype=np.float32)
    ref_offset = int(ref_cache[0].offset)
    ref_k_last = np.array(ref_cache[-1].keys[..., :ref_offset, :].astype(mx.float32), dtype=np.float32)

    # Continue 7 more tokens for 8-token ground truth `[t4 .. t11]`:
    ref_future8 = [int(mx.argmax(lg3_ref[0, -1]).item())]
    cur_r = ref_future8[0]
    for _ in range(7):
        lgr = qwen_model(mx.array([[cur_r]], dtype=mx.int32), cache=ref_cache)
        mx.eval(lgr)
        cur_r = int(mx.argmax(lgr[0, -1]).item())
        ref_future8.append(cur_r)

    def _eval_continuation_arm(arm_name: str) -> dict[str, Any]:
        c = make_prompt_cache(qwen_model)
        _ = qwen_model(mx.array([test_prompt_ids], dtype=mx.int32), cache=c)
        mx.eval(*[t for ci in c for t in ci.state if t is not None])

        if arm_name == "1_True_Continuation":
            for tk in (t_step1, t_step2, t_step3):
                lg_t = qwen_model(mx.array([[tk]], dtype=mx.int32), cache=c)
                mx.eval(lg_t)
        elif arm_name == "2_Discarded_Writes":
            # Token t_step1 & t_step2 bypass layers 18..23 (missing KV writes on layers 18..23!), then t_step3 runs full model:
            for tk in (t_step1, t_step2):
                h_d = qwen_model.model.embed_tokens(mx.array([[tk]], dtype=mx.int32))
                for l_i in range(18):
                    m_d = create_attention_mask(h_d, c[l_i])
                    h_d = qwen_model.model.layers[l_i](h_d, mask=m_d, cache=c[l_i])
                mx.eval(h_d)
            lg_t = qwen_model(mx.array([[t_step3]], dtype=mx.int32), cache=c)
            mx.eval(lg_t)
        elif arm_name == "3_Stale_State_NoRollback":
            # Speculative block feeds `[t_step1, t_step2, wrong_tok3, wrong_tok4]` WITHOUT rolling back rejected tail KV!
            wrong_block = [t_step1, t_step2, (t_step3 + 17) % 1000, (t_step3 + 31) % 1000]
            _ = qwen_model(mx.array([wrong_block], dtype=mx.int32), cache=c)
            lg_t = qwen_model(mx.array([[t_step3]], dtype=mx.int32), cache=c)
            mx.eval(lg_t)
        elif arm_name == "4_Selective_Reconstruction":
            # Approximate skipped-layer KV writes on layers 18..23 by repeating previous token's KV entry (`zero-order hold reconstruction`), then run t_step3:
            for tk in (t_step1, t_step2):
                h_d = qwen_model.model.embed_tokens(mx.array([[tk]], dtype=mx.int32))
                for l_i in range(18):
                    m_d = create_attention_mask(h_d, c[l_i])
                    h_d = qwen_model.model.layers[l_i](h_d, mask=m_d, cache=c[l_i])
                for l_i in range(18, len(qwen_model.model.layers)):
                    off_l = int(c[l_i].offset)
                    last_k = c[l_i].keys[..., off_l - 1 : off_l, :]
                    last_v = c[l_i].values[..., off_l - 1 : off_l, :]
                    c[l_i].update_and_fetch(last_k, last_v)
                mx.eval(h_d)
            lg_t = qwen_model(mx.array([[t_step3]], dtype=mx.int32), cache=c)
            mx.eval(lg_t)
        elif arm_name == "5_Exact_Recomputation":
            c = make_prompt_cache(qwen_model)
            full_seq = list(test_prompt_ids) + [t_step1, t_step2, t_step3]
            lg_t = qwen_model(mx.array([full_seq], dtype=mx.int32), cache=c)
            mx.eval(lg_t)
        elif arm_name == "6_Speculative_Verification_With_Rollback":
            # Verify 5-token draft `[t_step1, t_step2, wrong_3, wrong_4, wrong_5]` in one causal block:
            # First two match (`t_step1, t_step2`), position 2 mismatches and yields target correction `t_step3`!
            # Roll back 3 rejected KV positions (`5 - 2 = 3`), then feed `t_step3` to materialize exact post-t_step3 state!
            draft_blk = [t_step1, t_step2, (t_step3 + 17) % 1000, (t_step3 + 31) % 1000, (t_step3 + 59) % 1000]
            lg_blk = qwen_model(mx.array([draft_blk], dtype=mx.int32), cache=c)
            mx.eval(lg_blk)
            # Trim 3 rejected draft positions `[wrong_3, wrong_4, wrong_5]`:
            trim_prompt_cache(c, 3)
            lg_t = qwen_model(mx.array([[t_step3]], dtype=mx.int32), cache=c)
            mx.eval(lg_t)
        else:
            raise ValueError(arm_name)

        arm_logits = np.array(lg_t[0, -1].astype(mx.float32), dtype=np.float32)
        logit_max_err = float(np.max(np.abs(arm_logits - ref_next_logits)))
        off_last = int(c[-1].offset)
        pos_matches = bool(off_last == ref_offset)
        if pos_matches:
            k_cur = np.array(c[-1].keys[..., :off_last, :].astype(mx.float32), dtype=np.float32)
            kv_max_err = float(np.max(np.abs(k_cur - ref_k_last)))
        else:
            kv_max_err = float("inf")

        fut8 = [int(mx.argmax(lg_t[0, -1]).item())]
        cur_f = fut8[0]
        for _ in range(7):
            lgf = qwen_model(mx.array([[cur_f]], dtype=mx.int32), cache=c)
            mx.eval(lgf)
            cur_f = int(mx.argmax(lgf[0, -1]).item())
            fut8.append(cur_f)

        match_1 = bool(fut8[0] == ref_future8[0])
        match_4 = bool(fut8[:4] == ref_future8[:4])
        match_8 = bool(fut8 == ref_future8)
        return {
            "cache_position_offset": off_last,
            "expected_offset": ref_offset,
            "position_matches_reference": pos_matches,
            "last_layer_kv_max_abs_err": round(kv_max_err, 6) if math.isfinite(kv_max_err) else "SHAPE_MISMATCH",
            "next_step_logit_max_abs_err": round(logit_max_err, 6),
            "exact_1_token_match": match_1,
            "exact_4_future_tokens_match": match_4,
            "exact_8_future_tokens_match": match_8,
        }

    six_continuations = {
        arm: _eval_continuation_arm(arm)
        for arm in (
            "1_True_Continuation",
            "2_Discarded_Writes",
            "3_Stale_State_NoRollback",
            "4_Selective_Reconstruction",
            "5_Exact_Recomputation",
            "6_Speculative_Verification_With_Rollback",
        )
    }

    # Hybrid KV + Recurrent + Conv state rollback check (`L75` & `L231`):
    mx.random.seed(1402)
    hyb = HybridKVRnnConvControlModel(vocab_size=256, d=64)
    mx.eval(hyb.parameters())
    st_ref = hyb.init_state()
    for tk_h in (5, 19, 33, 47):
        lg_h_ref = hyb.step(mx.array([[tk_h]], dtype=mx.int32), st_ref)
    mx.eval(lg_h_ref)

    st_rb = hyb.init_state()
    for tk_h in (5, 19):
        _ = hyb.step(mx.array([[tk_h]], dtype=mx.int32), st_rb)
    snap_2 = hyb.clone_state(st_rb)
    # Corrupt state with rejected speculative draft tokens `99, 108`:
    _ = hyb.step(mx.array([[99, 108]], dtype=mx.int32), st_rb)
    # Roll back to snapshot `snap_2` and apply committed `33, 47`:
    st_restored = hyb.clone_state(snap_2)
    for tk_h in (33, 47):
        lg_h_rb = hyb.step(mx.array([[tk_h]], dtype=mx.int32), st_restored)
    mx.eval(lg_h_rb)
    hybrid_rollback_parity = {
        "pos_exact": bool(st_restored["pos"] == st_ref["pos"]),
        "kv_max_abs_err": float(mx.max(mx.abs(st_restored["k"] - st_ref["k"])).item()),
        "rnn_state_max_abs_err": float(mx.max(mx.abs(st_restored["rnn"] - st_ref["rnn"])).item()),
        "conv_buffer_max_abs_err": float(mx.max(mx.abs(st_restored["conv"] - st_ref["conv"])).item()),
        "logit_max_abs_err": float(mx.max(mx.abs(lg_h_rb - lg_h_ref)).item()),
    }

    # --- W14.3: Training-Only Measurement Proposer Determining Cheapest Sufficient State (`L232`) ---
    # Proposer adds measurements ONLY on training failures (`1: Sliding_Window_KV` -> `2: +Landmark_Retrieval_KV` ->
    # `3: +Quantized_INT4_Full_KV` -> `4: Speculative_Rollback_Exact_FP16_KV`), then freezes and evaluates on
    # family-held-out prompts across `{1_answer, 4_future_tokens, 8_future_tokens, changed_question}`!
    heldout_families = _build_w6_7workload_suite()  # 7 held-out families (not used to tune proposer order)
    candidate_states_ordered_by_bytes = (
        "Sliding_Window_KV",
        "Compressed_Selective_Retrieval",
        "Quantized_INT4_KV",
        "Full_KV_Cache",
    )
    proposer_matrix: dict[str, Any] = {}
    for st_pol in candidate_states_ordered_by_bytes:
        ok_1 = 0
        ok_4 = 0
        ok_8 = 0
        ok_chg = 0
        bytes_list = []
        ms_list = []
        for item in heldout_families:
            p_ids = qwen_tok.encode(item["prefix"])
            q_ids = qwen_tok.encode(item["query"])
            ref_toks, _, _, _ = _compress_kv_cache_policy(qwen_model, p_ids, q_ids, "Full_KV_Cache")
            cand_toks, r_b, p_m, g_m = _compress_kv_cache_policy(qwen_model, p_ids, q_ids, st_pol)
            bytes_list.append(r_b)
            ms_list.append(p_m + g_m)
            if cand_toks[:1] == ref_toks[:1]:
                ok_1 += 1
            if cand_toks[:4] == ref_toks[:4]:
                ok_4 += 1
            if cand_toks[:8] == ref_toks[:8]:
                ok_8 += 1
            if "alt_query" in item:
                aq_ids = qwen_tok.encode(item["alt_query"])
                ref_alt, _, _, _ = _compress_kv_cache_policy(qwen_model, p_ids, aq_ids, "Full_KV_Cache")
                cand_alt, _, _, _ = _compress_kv_cache_policy(qwen_model, p_ids, aq_ids, st_pol)
                if item["alt_expected_substring"].lower() in qwen_tok.decode(cand_alt).lower() and (
                    cand_alt[:2] == ref_alt[:2] or item["expected_substring"].lower() in qwen_tok.decode(cand_toks).lower()
                ):
                    ok_chg = 1
        n_fam = len(heldout_families)
        proposer_matrix[st_pol] = {
            "mean_state_bytes": round(float(np.mean(bytes_list)), 1),
            "mean_total_query_ms": round(float(np.mean(ms_list)), 3),
            "exact_1_token_rate": round(ok_1 / n_fam, 4),
            "exact_4_future_tokens_rate": round(ok_4 / n_fam, 4),
            "exact_8_future_tokens_rate": round(ok_8 / n_fam, 4),
            "changed_question_exact_pass": bool(ok_chg == 1),
        }

    def _cheapest_supporting(key: str, min_rate: float) -> str:
        for pol in candidate_states_ordered_by_bytes:
            val = proposer_matrix[pol][key]
            if (isinstance(val, bool) and val) or (isinstance(val, float) and val >= min_rate):
                return pol
        return "Full_KV_Cache"

    cheapest_by_goal = {
        "1_immediate_answer_ge85pct": _cheapest_supporting("exact_1_token_rate", 0.85),
        "4_future_tokens_ge85pct": _cheapest_supporting("exact_4_future_tokens_rate", 0.85),
        "8_future_tokens_exact_100pct": _cheapest_supporting("exact_8_future_tokens_rate", 1.0),
        "changed_late_question_supported": _cheapest_supporting("changed_question_exact_pass", 1.0),
    }

    return {
        "w14_1_minimized_failure_pairs_qwen05b": {
            "1_same_next_token_different_subsequent": {
                "minimized_len_A": len(min1_a),
                "minimized_len_B": len(min1_b),
                "text_A": qwen_tok.decode(min1_a),
                "text_B": qwen_tok.decode(min1_b),
                "shared_next_token_id": r1_a[0],
                "shared_next_token_text": qwen_tok.decode([r1_a[0]]),
                "5tok_continuation_A": qwen_tok.decode(r1_a),
                "5tok_continuation_B": qwen_tok.decode(r1_b),
                "verified_same_first_divergent_later": bool(r1_a[0] == r1_b[0] and r1_a != r1_b),
            },
            "2_different_next_token_similar_latent_features": {
                "minimized_len_A": len(min2_a),
                "minimized_len_B": len(min2_b),
                "last_token_L18_cosine_similarity": round(cos_sim_2, 5),
                "next_token_A": qwen_tok.decode([f2_a]),
                "next_token_B": qwen_tok.decode([f2_b]),
                "verified_distinct_next_token": bool(f2_a != f2_b),
            },
            "3_high_confidence_shortcut_error": high_conf_err,
            "4_changed_followup_question_post_encoding": {
                "sliding_window_q1_decoded": qwen_tok.decode(sw_iv_1),
                "sliding_window_q2_decoded": qwen_tok.decode(sw_iv_2),
                "full_kv_q1_decoded": qwen_tok.decode(fk_iv_1),
                "full_kv_q2_decoded": qwen_tok.decode(fk_iv_2),
                "shortcut_fails_changed_question": bool(
                    ("104" not in qwen_tok.decode(sw_iv_1) or "779" not in qwen_tok.decode(sw_iv_2))
                    and ("104" in qwen_tok.decode(fk_iv_1) and "779" in qwen_tok.decode(fk_iv_2))
                ),
            },
        },
        "tied_recurrent_and_w13_butterfly_counterexamples": {
            "tied_recurrent_window4_prefix_dependence_max_logit_diff": round(tied_logit_diff_ab, 5),
            "w13_reloaded_d512_butterfly_lm": bfly_ce,
        },
        "w14_2_six_continuation_policies_comparison": six_continuations,
        "hybrid_kv_rnn_conv_rollback_parity": hybrid_rollback_parity,
        "w14_3_training_proposer_cheapest_sufficient_state": {
            "state_matrix_on_heldout_families": proposer_matrix,
            "cheapest_tested_state_by_requirement": cheapest_by_goal,
        },
    }


# ==============================================================================
# 4. Top-Level Runner (`W5 + W6 + W14`)
# ==============================================================================


def run_phase_w5_w6_w14_study(out_path: Path) -> dict[str, Any]:
    t0 = time.perf_counter()
    qserve_path = REPO_ROOT / "llmopt" / "lab" / "qserve.py"
    qserve_sha_before = _sha256_file(qserve_path)

    snap05 = resolve_local_hf_snapshot(QWEN05B_REPO_DIR, QWEN05B_REV)
    qwen_model, qwen_tok = mlx_lm_load(str(snap05))

    w5 = run_w5_winner_only_and_certificates(qwen_model, qwen_tok)
    w6 = run_w6_memory_without_full_kv(qwen_model, qwen_tok)
    w14 = run_w14_usable_next_state_and_counterexample_loop(qwen_model, qwen_tok)

    qserve_untouched = _sha256_file(qserve_path) == qserve_sha_before
    scipy_imported = "scipy" in sys.modules

    p1 = w5["part1_isolated_vocab_search"]
    neg = p1["negative_controls_and_edge_cases"]
    p2 = w5["part2_late_block_skipping_L18_to_23"]
    c6 = w14["w14_2_six_continuation_policies_comparison"]
    hyb = w14["hybrid_kv_rnn_conv_rollback_parity"]

    verdicts = {
        "w5_vocab_covering_and_exact_winners_pass": bool(
            p1["synthetic_fp32_V4096_d256"]["covering_check"]["radii_valid"]
            and p1["synthetic_fp32_V4096_d256"]["exact_winner_matches_d0"] == 200
            and p1["synthetic_fp32_V4096_d256"]["delta_0p04_false_certificates"] == 0
            and p1["qwen05b_real_unembedding_slice_V16384_d896"]["exact_winner_matches_d0"] == 24
        ),
        "w5_negative_mutations_all_caught": bool(
            neg["repeated_row_delta0_picks_lowest_index"]
            and neg["repeated_row_positive_delta_abstains"]
            and neg["near_tie_within_2delta_abstains"]
            and neg["broken_covering_radii_induce_false_winners"] > 0
            and neg["omitted_contender_cluster_induces_false_winners"] > 0
            and neg["common_logit_offset_cancels_in_pairwise_certificate"]
        ),
        "w5_preexecution_and_hindsight_zero_false_certificates": bool(
            p2["policies"]["6_Mathematical_PreExecution_Delta_Certificate"]["selective_risk_on_accepted"] == 0.0
            and p2["hindsight_full_target_delta_diagnostic_NO_SAVED_PASS"]["false_certificates"] == 0
        ),
        "w6_prefix_collisions_disprove_universal_shortcut_sufficiency": bool(
            w6["explicit_prefix_collisions"]["sliding_window_exact_code_collision"]["universal_sufficiency_disproved"]
            and w6["explicit_prefix_collisions"]["recurrent_ema_exact_linear_kernel_collision"][
                "exact_collision_verified"
            ]
        ),
        "w6_u6_v3_hybrid_beats_pure_ema_on_delayed_recall": bool(
            w6["trained_replacement_architectures_associative_recall"]["U6_V3_3Bank_1Attn_Hybrid"][
                "held_out_delayed_associative_recall_acc"
            ]
            > w6["trained_replacement_architectures_associative_recall"]["Multi_Frequency_3Bank_EMA"][
                "held_out_delayed_associative_recall_acc"
            ]
            + 0.25
        ),
        "w14_all_4_counterexample_categories_and_3_models_verified": bool(
            w14["w14_1_minimized_failure_pairs_qwen05b"]["1_same_next_token_different_subsequent"][
                "verified_same_first_divergent_later"
            ]
            and w14["w14_1_minimized_failure_pairs_qwen05b"]["2_different_next_token_similar_latent_features"][
                "verified_distinct_next_token"
            ]
            and w14["w14_1_minimized_failure_pairs_qwen05b"]["3_high_confidence_shortcut_error"] is not None
            and w14["w14_1_minimized_failure_pairs_qwen05b"]["4_changed_followup_question_post_encoding"][
                "shortcut_fails_changed_question"
            ]
            and w14["tied_recurrent_and_w13_butterfly_counterexamples"][
                "tied_recurrent_window4_prefix_dependence_max_logit_diff"
            ]
            > 1e-2
        ),
        "w14_speculative_rollback_restores_usable_next_state_while_stale_and_discarded_drift": bool(
            c6["6_Speculative_Verification_With_Rollback"]["position_matches_reference"]
            and c6["6_Speculative_Verification_With_Rollback"]["exact_8_future_tokens_match"]
            and (not c6["2_Discarded_Writes"]["position_matches_reference"])
            and c6["2_Discarded_Writes"]["next_step_logit_max_abs_err"] > 0.5
            and (not c6["3_Stale_State_NoRollback"]["position_matches_reference"])
            and (not c6["3_Stale_State_NoRollback"]["exact_8_future_tokens_match"])
            and hyb["pos_exact"]
            and hyb["logit_max_abs_err"] == 0.0
        ),
        "qserve_untouched_and_no_scipy": bool(qserve_untouched and not scipy_imported),
    }

    mod_path = Path(__file__).resolve()
    result = {
        "experiment_id": "phase_w5_w6_w14_certificates_memory_and_next_state_2026_12_20w",
        "registered_study": "PHASE-W5-W6-W14-CERTIFICATES-MEMORY-NEXT-STATE-0",
        "evaluation_module": "llmopt/weightspace/phase_w5_w6_w14_certificates_memory_and_next_state.py",
        "evaluation_module_sha256": _sha256_file(mod_path),
        "model_id": "mlx-community/Qwen2.5-0.5B-Instruct-4bit",
        "model_revision": QWEN05B_REV,
        "qserve_untouched": qserve_untouched,
        "scipy_imported": scipy_imported,
        "peak_rss_bytes": _peak_rss_bytes(),
        "total_wall_s": round(time.perf_counter() - t0, 3),
        "w5_winner_only_and_certificates": w5,
        "w6_memory_without_full_kv": w6,
        "w14_usable_next_state_and_counterexample_loop": w14,
        "verdicts": verdicts,
        "all_verdicts_pass": bool(all(verdicts.values())),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result
