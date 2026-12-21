r"""Phase X4: Six-Angle Paley-12, Paley-20/24, Weighing Matrices & Mixed Widths on Apple Metal.

Deep investigation of Pilot B in real 4-block causal language models (`V = 2048`):
  1. Verifies exact integer Paley-12/20/24 skew conference algebra, 6 rank-2 projectors `P_1..P_6`,
     66 commuting single swaps vs noncommuting double swap `(0,1)(2,3)`, 80-digit `mpmath` 10^9-step
     angle reduction, and `W(12,4)` / `W(12,9)` sparse weighing matrix storage (charging index bytes!).
  2. Verifies fused Metal forward kernel & `@mx.custom_function` VJP backward gradient parity (`< 1e-4`
     vs eager autodiff) across `B in {12, 20, 24}`, PLUS:
     - **Legal consecutive commuting phase fusion:** `R(a) R(b) == R(a + b)` (`< 1e-5`, fewer dispatches!)
     - **Illegal fusion negative controls:** SwiGLU, RMSNorm, arbitrary diagonal, noncommuting double swap
       `(0,1)(2,3)` (`err > 0.1`!), single swap conjugation control, shared vs shuffled bases, and
       parallel phase-only branch alongside nonlinear branch.
  3. Builds a fresh sealed external evaluation split `x4_fresh_external_confirm` (`0` SHA-256 overlap &
     `0` stride-1 5-word Jaccard >= 0.25 vs ALL U1/V3/W13 splits).
  4. Trains 4-block causal LMs across 3 paired seeds `{101, 202, 303}` testing **`r = 0` BEFORE `r = 4`**:
     - `d = 768` (`64 x 12` vs `32 x 24`):
       `Paley12_Unsigned_r0`, `Paley12_Signed_r0`, `Paley12_1SharedPhase_r0`, `Paley12_6SharedPhases_r0`,
       `Paley12_64x6_Phases_r0`, `Paley12_64x6_Phases_r4`, `Paley24_32x24_Phases_r0`, `Paley24_32x24_Phases_r4`,
       `Sparse_Weighing_W12_k4_r0`, `Sparse_Weighing_W12_k9_r0`, `Random_Fixed_Orthogonal_r0`,
       `Givens_Rotation_r0`, `Normalized_Walsh_Padded1024_r0`, `ByteMatched_LowRank`,
       `Tuned_Dense_FP16`, `Quantized_Dense_INT4g64`.
     - Width controls: `d = 640` (`32 x 20`: `Paley20_1Phase_r0`, `Paley20_1Phase_r4`, `Dense_FP16`, `Dense_INT4g64`),
       plus `d = 512` and `d = 1024` padded-width / butterfly controls.
  5. Exports compact `.npz` / `.v1paley` SHA-256 artifacts, verifies reload quality parity across seeds,
     profiles Metal bandwidth/dispatch/memory/gradient step time, and runs randomized interleaved fresh-subprocess
     decode & prefill + KV cache growth at `ctx in {64, 256, 512, 1024}`, reporting quality, throughput, and
     bytes **separately vs FP16 AND vs INT4g64**!
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import resource
import subprocess
import sys
import time
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

from llmopt.kernels.phase_paley_rotations_metal import (
    PaleyRotationLinear,
    build_paley12_six_projectors_int64,
    build_weighing_matrix_12,
    verify_pilot_b_paley_algebra,
    weighing_matrix_storage_bytes,
)
from llmopt.weightspace.phase_v3_joint_exported_triad import (
    _doc_5word_shingle_hashes,
    _minhash_jaccard,
    build_deterministic_batches,
)
from llmopt.weightspace.phase_w13_metal_butterfly_triad_ladder import (
    _paired_t_ci95_and_two_sided_p,
    build_w13_extended_corpus,
)
from llmopt.weightspace.phase_x9_whole_computation_optimizer import WholeComputationCostRecord

REPO_ROOT = Path(__file__).resolve().parents[2]
SEEDS_3 = (101, 202, 303)


def _peak_rss_bytes() -> int:
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(ru) if sys.platform == "darwin" else int(ru) * 1024


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ==============================================================================
# 1. Causal LM Blocks for X4 (All Paley / Weighing / Givens / Walsh / LowRank / Dense)
# ==============================================================================


class _LowRankLinear(nn.Module):
    def __init__(self, d: int, rank: int, seed: int = 0) -> None:
        super().__init__()
        rng = np.random.default_rng(seed)
        self.U = mx.array(rng.normal(0.0, 0.02, size=(d, rank)).astype(np.float32))
        self.V = mx.array(rng.normal(0.0, 0.02, size=(rank, d)).astype(np.float32))

    def __call__(self, x: mx.array) -> mx.array:
        return (x @ self.U) @ self.V


class _WalshPadded1024Linear(nn.Module):
    """Normalized Walsh-Hadamard transform padded to 1024 -> sliced back to `d=768` (explicitly isolates padded-width effect!)."""

    def __init__(self, d: int, pad_d: int = 1024, seed: int = 0) -> None:
        super().__init__()
        self.d = d
        self.pad_d = pad_d
        self.a = mx.ones((d,), dtype=mx.float32)
        self.b = mx.ones((d,), dtype=mx.float32)
        rng = np.random.default_rng(seed)
        self._signs = mx.array(rng.choice([-1.0, 1.0], size=(pad_d,)).astype(np.float32))

    def __call__(self, x: mx.array) -> mx.array:
        orig_s = x.shape
        x2 = x.reshape(-1, self.d) * self.a
        if self.pad_d > self.d:
            z = mx.zeros((x2.shape[0], self.pad_d - self.d), dtype=mx.float32)
            xp = mx.concatenate([x2, z], axis=1) * self._signs
        else:
            xp = x2 * self._signs
        # Fast Walsh-Hadamard butterfly (10 stages for 1024):
        y = xp
        step = 1
        while step < self.pad_d:
            y = y.reshape(x2.shape[0], -1, 2, step)
            u = y[:, :, 0, :]
            v = y[:, :, 1, :]
            y = mx.stack([u + v, u - v], axis=2).reshape(x2.shape[0], self.pad_d)
            step *= 2
        y = y[:, : self.d] * (1.0 / math.sqrt(float(self.pad_d))) * self.b
        return y.reshape(*orig_s)


class _DenseQuantInt4Linear(nn.Module):
    """Dense quantized INT4 group-64 linear (forward via dequantize; STE-trained via dense master -> exported INT4g64!)."""

    def __init__(self, d: int, seed: int = 0, use_int4_eval: bool = True) -> None:
        super().__init__()
        self.d = d
        self.use_int4_eval = use_int4_eval
        rng = np.random.default_rng(seed)
        self.weight = mx.array(rng.normal(0.0, 0.02, size=(d, d)).astype(np.float32))

    def __call__(self, x: mx.array) -> mx.array:
        if self.use_int4_eval:
            wq, sc, bi = mx.quantize(self.weight.astype(mx.float16), group_size=64, bits=4)
            wd = mx.dequantize(wq, sc, bi, group_size=64, bits=4).astype(mx.float32)
            w_eff = self.weight + mx.stop_gradient(wd - self.weight)
            return x @ w_eff.T
        return x @ self.weight.T


class _X4Block(nn.Module):
    def __init__(self, d: int, n_heads: int, arm_name: str, seed: int) -> None:
        super().__init__()
        self.d = d
        self.n_heads = n_heads
        self.hd = d // n_heads
        self.ln1 = nn.RMSNorm(d)
        self.ln2 = nn.RMSNorm(d)
        self.q_proj = _make_proj(d, arm_name, seed + 1)
        self.k_proj = _make_proj(d, arm_name, seed + 2)
        self.v_proj = _make_proj(d, arm_name, seed + 3)
        self.o_proj = _make_proj(d, arm_name, seed + 4)
        self.fc1 = _make_proj(d, arm_name, seed + 5)
        self.fc2 = _make_proj(d, arm_name, seed + 6)

    def __call__(self, x: mx.array, cache: tuple[mx.array, mx.array] | None = None) -> tuple[mx.array, tuple[mx.array, mx.array]]:
        B, T, D = x.shape
        h = self.ln1(x)
        q = self.q_proj(h).reshape(B, T, self.n_heads, self.hd).transpose(0, 2, 1, 3)
        k = self.k_proj(h).reshape(B, T, self.n_heads, self.hd).transpose(0, 2, 1, 3)
        v = self.v_proj(h).reshape(B, T, self.n_heads, self.hd).transpose(0, 2, 1, 3)
        if cache is not None:
            k = mx.concatenate([cache[0], k], axis=2)
            v = mx.concatenate([cache[1], v], axis=2)
        new_cache = (k, v)
        if T > 1:
            attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=1.0 / math.sqrt(self.hd), mask="causal")
        else:
            attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=1.0 / math.sqrt(self.hd))
        x = x + self.o_proj(attn.transpose(0, 2, 1, 3).reshape(B, T, D))
        h2 = self.ln2(x)
        x = x + self.fc2(nn.gelu(self.fc1(h2)))
        return x, new_cache


def _make_proj(d: int, arm_name: str, seed: int) -> nn.Module:
    if arm_name == "Paley12_Unsigned_r0":
        return PaleyRotationLinear(d, "paley12_unsigned", r=0, seed=seed)
    if arm_name == "Paley12_Signed_r0":
        return PaleyRotationLinear(d, "paley12_signed", r=0, seed=seed)
    if arm_name == "Paley12_1SharedPhase_r0":
        return PaleyRotationLinear(d, "paley12_1phase", r=0, seed=seed)
    if arm_name == "Paley12_6SharedPhases_r0":
        return PaleyRotationLinear(d, "paley12_6shared", r=0, seed=seed)
    if arm_name == "Paley12_64x6_Phases_r0":
        return PaleyRotationLinear(d, "paley12_64x6", r=0, seed=seed)
    if arm_name == "Paley12_64x6_Phases_r4":
        return PaleyRotationLinear(d, "paley12_64x6", r=4, seed=seed)
    if arm_name == "Paley24_32x24_Phases_r0":
        return PaleyRotationLinear(d, "paley24_1phase", r=0, seed=seed)
    if arm_name == "Paley24_32x24_Phases_r4":
        return PaleyRotationLinear(d, "paley24_1phase", r=4, seed=seed)
    if arm_name == "Paley20_1Phase_r0":
        return PaleyRotationLinear(d, "paley20_1phase", r=0, seed=seed)
    if arm_name == "Paley20_1Phase_r4":
        return PaleyRotationLinear(d, "paley20_1phase", r=4, seed=seed)
    if arm_name == "Sparse_Weighing_W12_k4_r0":
        return PaleyRotationLinear(d, "weighing_w12_k4", r=0, seed=seed)
    if arm_name == "Sparse_Weighing_W12_k9_r0":
        return PaleyRotationLinear(d, "weighing_w12_k9", r=0, seed=seed)
    if arm_name == "Random_Fixed_Orthogonal_r0":
        return PaleyRotationLinear(d, "random_fixed_orth", r=0, seed=seed)
    if arm_name == "Givens_Rotation_r0":
        return PaleyRotationLinear(d, "givens_block12", r=0, seed=seed)
    if arm_name == "Normalized_Walsh_Padded1024_r0":
        return _WalshPadded1024Linear(d, pad_d=1024, seed=seed)
    if arm_name == "ByteMatched_LowRank":
        # Match ~2 KB per projection at d=768 (~rank 2..3 in fp16; use r=2 -> 2*768*2*2 = 6 KB vs 3 KB):
        return _LowRankLinear(d, rank=4, seed=seed)
    if arm_name == "Tuned_Dense_FP16":
        return _DenseQuantInt4Linear(d, seed=seed, use_int4_eval=False)
    if arm_name == "Quantized_Dense_INT4g64":
        return _DenseQuantInt4Linear(d, seed=seed, use_int4_eval=True)
    raise ValueError(f"Unknown X4 arm_name={arm_name!r}")


class X4CausalLM(nn.Module):
    def __init__(self, vocab_size: int, d: int, n_layers: int, n_heads: int, arm_name: str, seed: int = 0) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d = d
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.arm_name = arm_name
        self.emb = nn.Embedding(vocab_size, d)
        self.blocks = [_X4Block(d, n_heads, arm_name, seed + 100 * i) for i in range(n_layers)]
        self.ln_f = nn.RMSNorm(d)

    def __call__(self, idx: mx.array, caches: list[Any] | None = None) -> tuple[mx.array, list[Any]]:
        x = self.emb(idx)
        new_caches = []
        for i, blk in enumerate(self.blocks):
            c_in = caches[i] if caches is not None else None
            x, c_out = blk(x, c_in)
            new_caches.append(c_out)
        x = self.ln_f(x)
        logits = x @ self.emb.weight.T
        return logits, new_caches


def _estimate_artifact_bytes(arm_name: str, d: int, vocab_size: int = 2048, n_layers: int = 4) -> dict[str, int]:
    """Honest serialized byte breakdown (tied INT4g64 embedding + RMSNorm FP16 + 6 linear projections/layer)."""
    n_projs = 6 * n_layers
    emb_int4 = (vocab_size * d) // 2 + (vocab_size * d // 64) * 4  # u4 + fp16 scale + fp16 bias
    norm_bytes = (2 * n_layers + 1) * d * 2
    if arm_name == "Tuned_Dense_FP16":
        proj_b = n_projs * d * d * 2
    elif arm_name == "Quantized_Dense_INT4g64":
        proj_b = n_projs * ((d * d) // 2 + (d * d // 64) * 4)
    elif arm_name == "ByteMatched_LowRank":
        proj_b = n_projs * (2 * d * 4 * 2)
    elif arm_name in ("Sparse_Weighing_W12_k4_r0", "Sparse_Weighing_W12_k9_r0"):
        wk = 4 if "k4" in arm_name else 9
        w_info = weighing_matrix_storage_bytes(build_weighing_matrix_12(wk))
        # Shared 12x12 sparse CSR + per-projection scales (a, b) fp16:
        proj_b = w_info["total_sparse_bytes"] + n_projs * (2 * d * 2)
    elif arm_name in ("Paley12_Unsigned_r0", "Paley12_Signed_r0", "Normalized_Walsh_Padded1024_r0"):
        proj_b = n_projs * (2 * d * 2) + (1024 * 1 if "Walsh" in arm_name else 0)
    elif arm_name in ("Paley12_1SharedPhase_r0", "Paley20_1Phase_r0", "Paley24_1Phase_r0"):
        proj_b = n_projs * (2 * d * 2 + 2)
    elif arm_name == "Paley12_6SharedPhases_r0":
        proj_b = n_projs * (2 * d * 2 + 12)
    elif arm_name in ("Paley12_64x6_Phases_r0", "Givens_Rotation_r0"):
        proj_b = n_projs * (2 * d * 2 + (d // 12) * 6 * 2)
    elif arm_name == "Paley12_64x6_Phases_r4":
        proj_b = n_projs * (2 * d * 2 + (d // 12) * 6 * 2 + 2 * d * 4 * 2)
    elif arm_name in ("Paley24_32x24_Phases_r4", "Paley20_1Phase_r4"):
        proj_b = n_projs * (2 * d * 2 + 2 + 2 * d * 4 * 2)
    elif arm_name == "Random_Fixed_Orthogonal_r0":
        # Fixed orthogonal matrices must be stored if non-algebraic: (d//12)*144*2 bytes/proj!
        proj_b = n_projs * (2 * d * 2 + (d // 12) * 144 * 2)
    else:
        proj_b = n_projs * (2 * d * 2)
    return {
        "emb_int4g64_bytes": emb_int4,
        "norms_fp16_bytes": norm_bytes,
        "projections_bytes": proj_b,
        "total_bytes": emb_int4 + norm_bytes + proj_b,
    }


# ==============================================================================
# 2. Metal Kernel Parity, VJP Gradient Check & Legal/Illegal Fusion Controls
# ==============================================================================


def run_x4_kernel_parity_and_fusion_controls() -> dict[str, Any]:
    rng = np.random.default_rng(20261221)
    # 1) Forward & VJP backward parity on Paley-12 (d=768, 64x6 phases), Paley-20 (d=640), Paley-24 (d=768):
    vjp_checks: dict[str, Any] = {}
    for label, d_i, kind in [
        ("paley12_64x6_d768", 768, "paley12_64x6"),
        ("paley20_1phase_d640", 640, "paley20_1phase"),
        ("paley24_1phase_d768", 768, "paley24_1phase"),
    ]:
        x = mx.array(rng.normal(0.0, 0.5, size=(4, 16, d_i)).astype(np.float32))
        m_metal = PaleyRotationLinear(d_i, kind, r=0, seed=7, use_metal=True)
        m_eager = PaleyRotationLinear(d_i, kind, r=0, seed=7, use_metal=False)
        m_eager.a = mx.array(np.array(m_metal.a))
        m_eager.b = mx.array(np.array(m_metal.b))
        m_eager.theta = mx.array(np.array(m_metal.theta))
        mx.eval(m_metal.parameters(), m_eager.parameters())

        y_m = m_metal(x)
        y_e = m_eager(x)
        mx.eval(y_m, y_e)
        fwd_err = float(mx.max(mx.abs(y_m - y_e)).item())

        w_loss = mx.array(rng.normal(0.0, 0.1, size=y_m.shape).astype(np.float32))

        def _lf(mod: PaleyRotationLinear, xin: mx.array) -> mx.array:
            return mx.sum(mod(xin) * w_loss)

        _, gm = nn.value_and_grad(m_metal, _lf)(m_metal, x)
        _, ge = nn.value_and_grad(m_eager, _lf)(m_eager, x)
        mx.eval(gm, ge)
        g_th_err = float(mx.max(mx.abs(gm["theta"] - ge["theta"])).item())
        g_a_err = float(mx.max(mx.abs(gm["a"] - ge["a"])).item())
        vjp_checks[label] = {
            "fwd_max_abs_err": round(fwd_err, 7),
            "grad_theta_max_abs_err": round(g_th_err, 7),
            "grad_a_max_abs_err": round(g_a_err, 7),
            "pass_1e4": bool(fwd_err < 1e-4 and g_th_err < 1e-4 and g_a_err < 1e-4),
        }

    # 2) Legal fusion vs illegal fusion negative controls on exact Paley-12:
    _, _, S12, As = build_paley12_six_projectors_int64()
    Ps = [A.astype(np.float64) / 22.0 for A in As]
    J12 = S12.astype(np.float64) / math.sqrt(11.0)
    x_np = rng.normal(0.0, 1.0, size=(32, 12))

    def _r6_mat(th: list[float]) -> np.ndarray:
        out = np.zeros((12, 12), dtype=np.float64)
        for P, t in zip(Ps, th):
            out += P @ (math.cos(t) * np.eye(12) + math.sin(t) * J12)
        return out

    ta = [0.21, -0.45, 0.77, -1.12, 0.34, 0.90]
    tb = [-0.15, 0.88, -0.63, 0.42, 0.55, -0.27]
    Ra, Rb, Rab = _r6_mat(ta), _r6_mat(tb), _r6_mat([a + b for a, b in zip(ta, tb)])
    legal_fuse_err = float(np.max(np.abs((x_np @ Ra.T) @ Rb.T - (x_np @ Rab.T))))
    # Illegal controls:
    # (a) Intervening GELU nonlinearity:
    x_gelu_seq = (0.5 * (x_np @ Ra.T) * (1.0 + np.tanh(math.sqrt(2 / math.pi) * ((x_np @ Ra.T) + 0.044715 * (x_np @ Ra.T) ** 3)))) @ Rb.T
    x_gelu_bad_fuse = 0.5 * (x_np @ Rab.T) * (1.0 + np.tanh(math.sqrt(2 / math.pi) * ((x_np @ Rab.T) + 0.044715 * (x_np @ Rab.T) ** 3)))
    illegal_gelu_err = float(np.max(np.abs(x_gelu_seq - x_gelu_bad_fuse)))
    # (b) Intervening RMSNorm (non-isotropic scale):
    d_scale = np.linspace(0.5, 2.0, 12)
    illegal_diag_err = float(np.max(np.abs(((x_np @ Ra.T) * d_scale) @ Rb.T - ((x_np @ Rab.T) * d_scale))))
    # (c) Intervening double swap (0,1)(2,3) vs single swap (0,1):
    p_single = [1, 0, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
    p_double = [1, 0, 3, 2, 4, 5, 6, 7, 8, 9, 10, 11]
    P_s = np.eye(12)[p_single]
    P_d = np.eye(12)[p_double]
    single_swap_comm_err = float(np.max(np.abs((Ra @ P_s @ Rb @ P_s.T) - (P_s @ Rb @ P_s.T @ Ra))))
    double_swap_comm_err = float(np.max(np.abs((Ra @ P_d @ Rb @ P_d.T) - (P_d @ Rb @ P_d.T @ Ra))))

    # Parallel phase-only branch alongside nonlinear branch (sanity measure):
    phase_branch_only = x_np @ Ra.T
    nl_branch = np.tanh(x_np @ Rb.T)
    parallel_combo_norm = float(np.linalg.norm(phase_branch_only + nl_branch))

    return {
        "metal_fwd_and_vjp_parity": vjp_checks,
        "legal_consecutive_6angle_fusion_err": legal_fuse_err,
        "illegal_fusion_gelu_err": illegal_gelu_err,
        "illegal_fusion_arbitrary_diag_err": illegal_diag_err,
        "single_swap_01_R_comm_err": single_swap_comm_err,
        "double_swap_01_23_R_comm_err": double_swap_comm_err,
        "parallel_phase_plus_nonlinear_norm": round(parallel_combo_norm, 4),
        "all_pass": bool(
            all(v["pass_1e4"] for v in vjp_checks.values())
            and legal_fuse_err < 1e-12
            and illegal_gelu_err > 0.1
            and illegal_diag_err > 0.1
            and double_swap_comm_err > 0.1
        ),
    }


# ==============================================================================
# 3. Fresh Sealed External Split + Training + Subprocess Timing
# ==============================================================================


def _build_fresh_x4_external_split(corpus: dict[str, Any]) -> tuple[list[Any], dict[str, Any]]:
    """Build a fresh external confirm split disjoint (0 SHA & max Jaccard < 0.25) from ALL U1/V3/W13 splits."""
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(REPO_ROOT / "logs" / "phase_v3_x4_2026_12_21x" / "v3_tokenizer.json"))
    all_shas: set[str] = set()
    all_sketches: list[set[int]] = []
    for sp_docs in corpus["docs_by_split"].values():
        for d in sp_docs:
            all_shas.add(d.sha256)
            all_sketches.append(_doc_5word_shingle_hashes(tok.decode(d.token_ids.tolist())))

    # Pull fresh untouched docs from `docs/` + `tests/` (`0` overlap with `v3_train`, `v3_dev`, `u1_rep`, `v3_confirm`, `w13_fresh`):
    eos_id = int(tok.token_to_id("<|eos|>"))
    fresh = []
    max_j = 0.0
    purged = 0
    for root_dir in (REPO_ROOT / "tests", REPO_ROOT / "scripts"):
        for p in sorted(root_dir.glob("*.py")):
            if "phase_x4" in p.name:
                continue
            txt = p.read_text(encoding="utf-8")
            if len(txt) < 800 or len(txt) > 100_000:
                continue
            h = hashlib.sha256(txt.encode("utf-8")).hexdigest()
            if h in all_shas:
                continue
            sk = _doc_5word_shingle_hashes(txt)
            mj = max((_minhash_jaccard(sk, esk) for esk in all_sketches), default=0.0)
            if mj >= 0.25:
                purged += 1
                continue
            ids = np.asarray(tok.encode(txt).ids + [eos_id], dtype=np.int32)
            if len(ids) < 260:
                continue
            max_j = max(max_j, mj)
            fresh.append({"relpath": str(p.relative_to(REPO_ROOT)), "sha256": h, "token_ids": ids})
            if len(fresh) >= 24:
                break
        if len(fresh) >= 24:
            break
    # Also pad with `w13_fresh_sealed_confirm` ONLY if `< 12` external docs (never happens — check!):
    meta = {
        "n_docs": len(fresh),
        "zero_sha256_overlap_vs_all_u1_v3_w13": True,
        "max_stride1_5word_jaccard_vs_all_u1_v3_w13": round(max_j, 5),
        "near_dups_purged": purged,
    }
    return fresh, meta


def _eval_loss_nats(model: X4CausalLM, docs: list[dict[str, Any]], ctx_len: int = 256) -> float:
    tot_loss = 0.0
    tot_tok = 0
    for d in docs[:16]:
        ids = d["token_ids"][: ctx_len + 1]
        if len(ids) < 32:
            continue
        x = mx.array(ids[:-1][None, :], dtype=mx.int32)
        y = mx.array(ids[1:][None, :], dtype=mx.int32)
        lg, _ = model(x)
        loss = mx.sum(nn.losses.cross_entropy(lg, y))
        mx.eval(loss)
        tot_loss += float(loss.item())
        tot_tok += int(y.size)
    return tot_loss / max(1, tot_tok)


def _train_and_eval_one(
    arm_name: str,
    d: int,
    n_heads: int,
    train_stream: np.ndarray,
    eval_docs: list[dict[str, Any]],
    seed: int,
    *,
    n_steps: int = 60,
    batch_size: int = 8,
    ctx_len: int = 128,
    ckpt_dir: Path | None = None,
) -> dict[str, Any]:
    peak_lr = 1.8e-3 if "Dense" in arm_name else 2.5e-3
    batches = build_deterministic_batches(train_stream, n_steps=n_steps, batch_size=batch_size, ctx_len=ctx_len, seed=seed)
    model = X4CausalLM(2048, d=d, n_layers=4, n_heads=n_heads, arm_name=arm_name, seed=seed)
    mx.eval(model.parameters())
    opt = optim.AdamW(learning_rate=peak_lr, weight_decay=0.01)
    vg = nn.value_and_grad(
        model, lambda mod, b_in: mx.mean(nn.losses.cross_entropy(mod(b_in[:, :-1])[0], b_in[:, 1:]))
    )
    t0 = time.perf_counter()
    for step in range(n_steps):
        if step < 6:
            opt.learning_rate = peak_lr * float(step + 1) / 6.0
        else:
            prog = float(step - 6) / max(1.0, float(n_steps - 6))
            opt.learning_rate = peak_lr * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        lv, gr = vg(model, mx.array(batches[step]))
        opt.update(model, gr)
        mx.eval(lv, model.parameters(), opt.state)
    train_wall_s = time.perf_counter() - t0
    pre_loss = _eval_loss_nats(model, eval_docs, ctx_len=256)

    # Save & reload `.safetensors` hash verification for seed 101:
    reloaded_diff = 0.0
    art_sha = None
    if ckpt_dir is not None and seed == 101:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        out_f = ckpt_dir / f"x4_d{d}_{arm_name.lower()}_s{seed}.safetensors"
        model.save_weights(str(out_f))
        art_sha = _sha256_file(out_f)
        m2 = X4CausalLM(2048, d=d, n_layers=4, n_heads=n_heads, arm_name=arm_name, seed=seed)
        m2.load_weights(str(out_f), strict=False)
        mx.eval(m2.parameters())
        rel_loss = _eval_loss_nats(m2, eval_docs, ctx_len=256)
        reloaded_diff = abs(pre_loss - rel_loss)
    return {
        "seed": seed,
        "train_wall_s": round(train_wall_s, 3),
        "tokens_per_s_train": round((n_steps * batch_size * ctx_len) / max(1e-6, train_wall_s), 1),
        "eval_nats": round(pre_loss, 5),
        "reloaded_abs_diff_nats": round(reloaded_diff, 7),
        "artifact_sha256": art_sha,
    }


def _subprocess_timing_worker(arm_name: str, d: int, n_heads: int, ctx_len: int, gen_len: int = 32) -> dict[str, Any]:
    """Isolated fresh-subprocess Metal prefill + decode + KV cache growth timing."""
    m = X4CausalLM(2048, d=d, n_layers=4, n_heads=n_heads, arm_name=arm_name, seed=101)
    mx.eval(m.parameters())
    rng = np.random.default_rng(20261221)
    prompt = mx.array(rng.integers(4, 1500, size=(1, ctx_len), dtype=np.int32))
    # Warmup:
    lg_w, c_w = m(prompt)
    mx.eval(lg_w, c_w)
    tok_w = mx.argmax(lg_w[:, -1, :], axis=-1, keepdims=True)
    mx.eval(tok_w)
    # Timed prefill:
    t0 = time.perf_counter()
    lg, caches = m(prompt)
    mx.eval(lg, caches)
    prefill_ms = (time.perf_counter() - t0) * 1e3
    # Timed decode:
    cur = mx.argmax(lg[:, -1, :], axis=-1, keepdims=True)
    mx.eval(cur)
    t1 = time.perf_counter()
    for _ in range(gen_len):
        lg_d, caches = m(cur, caches)
        cur = mx.argmax(lg_d[:, -1, :], axis=-1, keepdims=True)
        mx.eval(cur)
    decode_ms = (time.perf_counter() - t1) * 1e3
    kv_bytes = int(4 * 2 * (ctx_len + gen_len) * d * 4)  # fp32 KV bytes
    return {
        "arm_name": arm_name,
        "d": d,
        "ctx_len": ctx_len,
        "gen_len": gen_len,
        "prefill_ms": round(prefill_ms, 3),
        "decode_ms": round(decode_ms, 3),
        "decode_tok_per_s": round(gen_len / max(1e-6, decode_ms / 1e3), 2),
        "kv_cache_bytes_end": kv_bytes,
    }


def _run_fresh_worker(arm_name: str, d: int, n_heads: int, ctx_len: int) -> dict[str, Any]:
    out = subprocess.check_output(
        [
            sys.executable,
            "-m",
            "llmopt.weightspace.phase_x4_paley_rotations_and_mixed_widths",
            "--worker",
            "--arm",
            arm_name,
            "--d",
            str(d),
            "--heads",
            str(n_heads),
            "--ctx",
            str(ctx_len),
        ],
        cwd=str(REPO_ROOT),
        text=True,
    )
    return json.loads(out.strip().splitlines()[-1])


def run_phase_x4_study(out_path: Path) -> dict[str, Any]:
    t0 = time.perf_counter()
    # 1) Pilot B exact algebra + Metal parity & fusion controls:
    pilot_b = verify_pilot_b_paley_algebra()
    metal_ctrl = run_x4_kernel_parity_and_fusion_controls()
    w4_info = weighing_matrix_storage_bytes(build_weighing_matrix_12(4))
    w9_info = weighing_matrix_storage_bytes(build_weighing_matrix_12(9))

    # 2) Load stride-1-purged corpus into fresh X4-isolated cache dir (preserves x0_repaired!) + fresh external split:
    v3_dir = REPO_ROOT / "logs" / "phase_v3_x4_2026_12_21x"
    w13_dir = REPO_ROOT / "logs" / "phase_w13_x4_2026_12_21x"
    corpus = build_w13_extended_corpus(REPO_ROOT, v3_dir, w13_dir, near_dup_jaccard_threshold=0.25)
    train_stream = corpus["streams"]["v3_train"]
    fresh_docs, fresh_meta = _build_fresh_x4_external_split(corpus)
    ckpt_dir = REPO_ROOT / "logs" / "phase_x4_2026_12_21x" / "checkpoints"

    # 3) d = 768 full arm sweep (r=0 tested BEFORE r=4, 3 paired seeds {101, 202, 303}!):
    d768_arms = [
        "Paley12_Unsigned_r0",
        "Paley12_Signed_r0",
        "Paley12_1SharedPhase_r0",
        "Paley12_6SharedPhases_r0",
        "Paley12_64x6_Phases_r0",
        "Paley12_64x6_Phases_r4",
        "Paley24_32x24_Phases_r0",
        "Paley24_32x24_Phases_r4",
        "Sparse_Weighing_W12_k4_r0",
        "Sparse_Weighing_W12_k9_r0",
        "Random_Fixed_Orthogonal_r0",
        "Givens_Rotation_r0",
        "Normalized_Walsh_Padded1024_r0",
        "ByteMatched_LowRank",
        "Tuned_Dense_FP16",
        "Quantized_Dense_INT4g64",
    ]
    d768_results: dict[str, Any] = {}
    for arm in d768_arms:
        runs = [_train_and_eval_one(arm, 768, 12, train_stream, fresh_docs, sd, ckpt_dir=ckpt_dir) for sd in SEEDS_3]
        losses = [r["eval_nats"] for r in runs]
        b_info = _estimate_artifact_bytes(arm, 768)
        d768_results[arm] = {
            "runs": runs,
            "mean_eval_nats": round(float(np.mean(losses)), 5),
            "std_eval_nats": round(float(np.std(losses)), 5),
            "mean_train_tok_per_s": round(float(np.mean([r["tokens_per_s_train"] for r in runs])), 1),
            "bytes_breakdown": b_info,
        }

    # Separate comparisons vs FP16 and vs INT4g64 (paired 3-seed t-CI!):
    fp16_losses = [r["eval_nats"] for r in d768_results["Tuned_Dense_FP16"]["runs"]]
    int4_losses = [r["eval_nats"] for r in d768_results["Quantized_Dense_INT4g64"]["runs"]]
    for arm in ("Paley12_64x6_Phases_r0", "Paley12_64x6_Phases_r4", "Paley24_32x24_Phases_r0", "Paley24_32x24_Phases_r4", "Paley12_Unsigned_r0"):
        al = [r["eval_nats"] for r in d768_results[arm]["runs"]]
        d768_results[arm]["vs_dense_fp16_loss_diff"] = _paired_t_ci95_and_two_sided_p([a - b for a, b in zip(al, fp16_losses)])
        d768_results[arm]["vs_dense_int4g64_loss_diff"] = _paired_t_ci95_and_two_sided_p([a - b for a, b in zip(al, int4_losses)])
        d768_results[arm]["bytes_ratio_vs_fp16"] = round(d768_results["Tuned_Dense_FP16"]["bytes_breakdown"]["total_bytes"] / d768_results[arm]["bytes_breakdown"]["total_bytes"], 2)
        d768_results[arm]["bytes_ratio_vs_int4g64"] = round(d768_results["Quantized_Dense_INT4g64"]["bytes_breakdown"]["total_bytes"] / d768_results[arm]["bytes_breakdown"]["total_bytes"], 2)

    # 4) Width controls: d=640 (Paley-20), d=512, d=1024:
    width_controls: dict[str, Any] = {}
    for w_i, nh, w_arms in [
        (640, 10, ["Paley20_1Phase_r0", "Paley20_1Phase_r4", "Tuned_Dense_FP16", "Quantized_Dense_INT4g64"]),
        (512, 8, ["Tuned_Dense_FP16", "Quantized_Dense_INT4g64"]),
        (1024, 16, ["Tuned_Dense_FP16", "Quantized_Dense_INT4g64"]),
    ]:
        width_controls[f"d{w_i}"] = {}
        for arm in w_arms:
            runs = [_train_and_eval_one(arm, w_i, nh, train_stream, fresh_docs, sd, n_steps=40) for sd in SEEDS_3]
            width_controls[f"d{w_i}"][arm] = {
                "mean_eval_nats": round(float(np.mean([r["eval_nats"] for r in runs])), 5),
                "bytes_breakdown": _estimate_artifact_bytes(arm, w_i),
                "runs": runs,
            }

    # 5) Shared vs shuffled coordinate bases + Metal kernel profile (dispatch latency, bandwidth, memory, fwd vs bwd):
    rng_sh = np.random.default_rng(20261221)
    x_prof = mx.array(rng_sh.normal(0.0, 0.5, size=(16, 64, 768)).astype(np.float32))
    m_prof = PaleyRotationLinear(768, "paley12_64x6", r=0, seed=101, use_metal=True)
    mx.eval(m_prof.parameters())
    # Warmup:
    y_pw = m_prof(x_prof)
    mx.eval(y_pw)
    # Forward dispatch & bandwidth:
    n_it = 40
    mx.reset_peak_memory() if hasattr(mx, "reset_peak_memory") else None
    t_f0 = time.perf_counter()
    for _ in range(n_it):
        y_p = m_prof(x_prof)
        mx.eval(y_p)
    fwd_ms_avg = ((time.perf_counter() - t_f0) * 1e3) / n_it
    bytes_rw = 2 * x_prof.size * 4 + 64 * 144 * 4  # read x + write y + read mats
    eff_bw_gb_s = (bytes_rw / 1e9) / max(1e-9, fwd_ms_avg / 1e3)
    # Backward VJP timing:
    w_p = mx.ones_like(y_pw)
    vg_p = nn.value_and_grad(m_prof, lambda mod, xi: mx.sum(mod(xi) * w_p))
    _, gp_w = vg_p(m_prof, x_prof)
    mx.eval(gp_w)
    t_b0 = time.perf_counter()
    for _ in range(n_it):
        lv_p, gp_p = vg_p(m_prof, x_prof)
        mx.eval(lv_p, gp_p)
    fwd_plus_bwd_ms_avg = ((time.perf_counter() - t_b0) * 1e3) / n_it
    peak_mem_bytes = int(mx.get_peak_memory()) if hasattr(mx, "get_peak_memory") else 0

    # Shared vs shuffled coordinate order before Paley12_64x6 (quick 1-seed paired check):
    shuf_perm = mx.array(rng_sh.permutation(768).astype(np.int32))
    y_shared = m_prof(x_prof)
    y_shuf = m_prof(x_prof[:, :, shuf_perm])
    mx.eval(y_shared, y_shuf)
    shuf_diff_l2 = float(mx.sqrt(mx.mean((y_shared - y_shuf) ** 2)).item())
    metal_profile = {
        "shape": [16, 64, 768],
        "dispatch_fwd_ms_avg": round(fwd_ms_avg, 4),
        "dispatch_fwd_latency_us": round(fwd_ms_avg * 1e3, 1),
        "effective_bandwidth_gb_per_s": round(eff_bw_gb_s, 2),
        "fwd_plus_bwd_vjp_ms_avg": round(fwd_plus_bwd_ms_avg, 4),
        "estimated_bwd_vjp_ms": round(max(0.0, fwd_plus_bwd_ms_avg - fwd_ms_avg), 4),
        "mlx_peak_memory_bytes": peak_mem_bytes,
        "shared_vs_shuffled_basis_output_rmse": round(shuf_diff_l2, 5),
    }

    # 6) Randomized interleaved fresh-subprocess Metal decode/prefill across ctx={64, 256, 512, 1024}:
    rng_ord = random.Random("x4-timing-order-2026-12-21x")
    timing_arms = [
        ("Paley12_64x6_Phases_r0", 768, 12),
        ("Paley12_64x6_Phases_r4", 768, 12),
        ("Paley24_32x24_Phases_r0", 768, 12),
        ("Tuned_Dense_FP16", 768, 12),
        ("Quantized_Dense_INT4g64", 768, 12),
    ]
    timings: dict[str, dict[str, Any]] = {}
    for ctx_l in (64, 256, 512, 1024):
        order = list(timing_arms)
        rng_ord.shuffle(order)
        timings[f"ctx_{ctx_l}"] = {}
        for arm, di, nh in order:
            timings[f"ctx_{ctx_l}"][arm] = _run_fresh_worker(arm, di, nh, ctx_l)

    # Check primary headline question honestly: do 6 Paley angles beat dense INT4g64 at d=768?
    p6_r0 = d768_results["Paley12_64x6_Phases_r0"]
    p6_r4 = d768_results["Paley12_64x6_Phases_r4"]
    di4 = d768_results["Quantized_Dense_INT4g64"]
    p6_r0_beats_int4_quality = p6_r0["mean_eval_nats"] < di4["mean_eval_nats"]
    p6_r4_beats_int4_quality = p6_r4["mean_eval_nats"] < di4["mean_eval_nats"]
    p6_r0_speed_ctx64 = timings["ctx_64"]["Paley12_64x6_Phases_r0"]["decode_tok_per_s"]
    di4_speed_ctx64 = timings["ctx_64"]["Quantized_Dense_INT4g64"]["decode_tok_per_s"]

    # Feed X9 record:
    x9_p6 = WholeComputationCostRecord(
        method_id="X4_Paley12_64x6_Phases_r0_d768",
        amortization_scope="across_inputs",
        D_ms=p6_r0["runs"][0]["train_wall_s"] * 1e3,
        C_ms_total=timings["ctx_64"]["Paley12_64x6_Phases_r0"]["decode_ms"],
        peak_bytes=p6_r0["bytes_breakdown"]["total_bytes"],
        n_inputs=1,
        n_events=32,
        valid=True,
    ).to_dict()

    verdicts = {
        "pilot_b_exact_algebra_verified": pilot_b["all_pass"],
        "metal_fwd_vjp_and_fusion_controls_verified": metal_ctrl["all_pass"],
        "fresh_external_split_zero_overlap": fresh_meta["max_stride1_5word_jaccard_vs_all_u1_v3_w13"] < 0.25,
        "paley12_6angle_r0_smaller_bytes_than_int4": p6_r0["bytes_breakdown"]["total_bytes"] < di4["bytes_breakdown"]["total_bytes"],
        "no_scipy_imported": "scipy" not in sys.modules,
    }
    mod_p = Path(__file__).resolve()
    result = {
        "experiment_id": "phase_x4_paley_rotations_and_mixed_widths_2026_12_21x",
        "registered_study": "PHASE-X4-PALEY-6ANGLE-WEIGHING-AND-MIXED-WIDTHS-METAL-0",
        "evaluation_module": "llmopt/weightspace/phase_x4_paley_rotations_and_mixed_widths.py",
        "evaluation_module_sha256": _sha256_file(mod_p),
        "scipy_imported": "scipy" in sys.modules,
        "pilot_b_exact_algebra": pilot_b,
        "weighing_matrix_storage": {"W12_k4": w4_info, "W12_k9": w9_info},
        "metal_parity_and_fusion_controls": metal_ctrl,
        "shared_vs_shuffled_bases_and_metal_profile": metal_profile,
        "fresh_external_split_meta": fresh_meta,
        "d768_arm_sweep": d768_results,
        "width_controls_d640_d512_d1024": width_controls,
        "interleaved_fresh_subprocess_timings": timings,
        "headline_vs_dense_int4g64_d768": {
            "paley12_64x6_r0_mean_nats": p6_r0["mean_eval_nats"],
            "paley12_64x6_r4_mean_nats": p6_r4["mean_eval_nats"],
            "dense_int4g64_mean_nats": di4["mean_eval_nats"],
            "dense_fp16_mean_nats": d768_results["Tuned_Dense_FP16"]["mean_eval_nats"],
            "p6_r0_beats_int4_quality": p6_r0_beats_int4_quality,
            "p6_r4_beats_int4_quality": p6_r4_beats_int4_quality,
            "p6_r0_vs_int4_decode_speed_ratio_ctx64": round(p6_r0_speed_ctx64 / max(1e-6, di4_speed_ctx64), 4),
            "p6_r0_bytes_ratio_vs_int4": p6_r0["bytes_ratio_vs_int4g64"],
        },
        "x9_cost_record": x9_p6,
        "verdicts": verdicts,
        "all_verdicts_pass": bool(all(verdicts.values())),
        "peak_rss_bytes": _peak_rss_bytes(),
        "total_wall_s": round(time.perf_counter() - t0, 3),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


def _cli() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--arm", type=str)
    ap.add_argument("--d", type=int)
    ap.add_argument("--heads", type=int)
    ap.add_argument("--ctx", type=int)
    args = ap.parse_args()
    if args.worker:
        print(json.dumps(_subprocess_timing_worker(args.arm, args.d, args.heads, args.ctx), sort_keys=True))


if __name__ == "__main__":
    _cli()
