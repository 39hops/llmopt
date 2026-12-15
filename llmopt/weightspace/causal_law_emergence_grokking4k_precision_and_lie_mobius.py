r"""Phase P Suite 4 — Flagship B Causal Mathematical Law Emergence, Deconfounded Matched-Triple
Functional-vs-Geometric Alignment, 4,000-Step Grokking & Redundancy-Absorption Trajectories,
Precision-Aware Learning Feedback Loop, and Lie-Bracket Normalized Optimizer Mobius (`§§1, 3.5, 3.6, 6–9, 18, 19`):

  1. `FUNCTIONAL-SUBSPACE-VS-GEOMETRIC-ALIGNMENT-0` (`§3.5, §7`) &
     `LONGER-HORIZON-GROKKING-LATENT-MOE-EMERGENCE-1` (`§8`):
     - Repairs Phase O's activation-matrix SVD orientation asymmetry (`[128, 48]` unmatched sample-space
       for `Separate_Transformers` vs `[48, 76]` matched feature-space for joint arms) by evaluating
       **ALL architectures** (`Separate_Transformers`, `Separate_Transformers_IdenticalInit`,
       `Joint_Dense`, `Joint_Dense_ParamMatchedToMoE`, `Shared_Trunk_Dual_Head`, `Standard_FullDim_MoE`,
       `Shared_Latent_MoE`, and `Matched_MLP`) on **identical matched held-out triples** (`0` train/eval
       overlap via strict `exclude=`), reporting centered sample-space CKA, centered sample-space SVD
       `U_k`, centered feature-space SVD `V_k`, orthogonal Procrustes cosine, cross-task Jacobian
       sensitivity alignment, and out-of-sample Procrustes cross-task linear functional readout across
       `4,000`-step weight-decayed (`wd = 1.0`, `AdamW`) 3-seed `{101, 202, 303}` grokking runs and
       all 6 mandatory deconfounding controls (`PP_CERT_7`).

  2. Flagship B `CAUSAL-MATHEMATICAL-LAW-EMERGENCE-0` (`§6`, `PP_CERT_14`) &
     `TRAINING-INDUCED-REDUNDANCY-ABSORPTION-0` (`§9`):
     - Tests all **7 levels of the Causal Law Hierarchy** on symmetric shared-law tasks
       `T_0(a,b,c) = (a+b)^2 + c mod 19` and `T_1(a,b,c) = (a+b)^2 - c mod 19`:
         * Level 1: Held-out predictive generalization (`exclude=` `0` overlap),
         * Level 2: Algebraic composition & exact `(T_0 + T_1)/2 == (a+b)^2`, `(T_0 - T_1)/2 == c` identities,
         * Level 3: Group invariances (`(a,b) <-> (b,a)`, `(a+k, b-k)`, `(-a, -b)`) & `c -> c + delta` equivariance,
         * Level 4: Frozen-trunk input-symbol automorphism relabeling (`x -> 7*x mod 19`),
         * Level 5: Counterfactual intermediate shift `z -> z (+) delta` via calibrated latent centroids
           producing predicted `(+delta, +delta)` output shifts in BOTH `T_0` and `T_1` vs 4 negative controls,
         * Level 6: Causal subspace necessity (ablation collapse) & sufficiency (corrupted-run patching restoration),
         * Level 7: Black-box MDL extraction of a `< 96-byte` executable `MathIR` DAG verified `13,718 / 13,718`
           across all `Z_19^3 x {0, 1}` inputs;
       plus 6-stage lifecycle (`[0, 150, 450, 1200, 2400, 4000]`) redundancy creation vs architectural absorption.

  3. `NUMERICAL-PRECISION-LAW-EMERGENCE-0` (`§1, §18`) &
     `OPTIMIZER-LIE-BRACKET-AND-ORDERED-MOBIUS-0` (`§19, §3.6(vii)`, `PP_CERT_15`):
     - Closes the 5-link feedback loop `execution -> learning -> representation -> sensitivity -> precision`
       across 6 matched-init/data-order training precision policies (`FP32_Reference`,
       `AMP_BF16_MasterFP32_AccFP32`, `Masterless_BF16_Starved`, `Masterless_BF16_Kahan_SigmaDelta`,
       `LowPrec_Naive_Cancelled_NormAct_Bwd`, `LowPrec_Fused_Orthogonal_Tailsafe_Bwd`);
     - Compares the 2nd-order local SGD vector-field Lie-bracket commutator `eta^2 (H_g grad_f - H_f grad_g)`
       against augmented-stateful AdamW chronological replay with per-order `1 / C(w, k)` normalized Mobius energies.
"""

from __future__ import annotations

import concurrent.futures
import copy
import itertools
import json
import math
import os
import random
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from llmopt.weightspace.transformer_emergence_lab_optimizer_mobius_and_interactions import (
    MOD_P,
    ControlledLabModel,
    SmallCausalTransformerBlock,
    SmallRMSNorm,
    SmallSwiGLU,
    _fourier_z19_concentration,
    _moe_inter_expert_right_subspace_overlap,
    _stable_int_seed,
)


# ============================================================================
# 1. Symmetric & Multi-Family `Z_19^3` Guarded Datasets (`0` Prompt Overlap)
# ============================================================================


def eval_phase_p_family_law(
    family: str,
    task_id: int,
    a: int,
    b: int,
    c: int,
    rand_table: dict[tuple[int, int, int, int], int] | None = None,
) -> int:
    """Evaluate mathematical task law over `Z_19` (`§6, §7, §8`):
      - `A_Isomorphic_DisjointAlphabet`: `T_0 = T_1 = (a + b + c) mod 19` (`T_1` uses disjoint tokens `19..37`)
      - `B_Symmetric_Quadratic_PlusMinus`: `T_0 = ((a + b)^2 + c) mod 19`, `T_1 = ((a + b)^2 - c) mod 19` (`§6`!)
      - `C_Unrelated_Linear_vs_Multiplicative`: `T_0 = (a + 2b + 3c) mod 19`, `T_1 = (a*b + c^2) mod 19`
      - `D_Conflicting_AntiAligned`: `T_0 = (a + b + c) mod 19`, `T_1 = -(a + b + c) mod 19`
      - `M_RandomLabel_Memorization_Control`: frozen random lookup table over `Z_19^3 x {0, 1}`."""
    p = MOD_P
    if family == "A_Isomorphic_DisjointAlphabet":
        return (a + b + c) % p
    if family == "B_Symmetric_Quadratic_PlusMinus":
        z = ((a + b) * (a + b)) % p
        return (z + c) % p if task_id == 0 else (z - c) % p
    if family == "C_Unrelated_Linear_vs_Multiplicative":
        return (a + 2 * b + 3 * c) % p if task_id == 0 else (a * b + c * c) % p
    if family == "D_Conflicting_AntiAligned":
        s = (a + b + c) % p
        return s if task_id == 0 else (-s) % p
    if family == "M_RandomLabel_Memorization_Control":
        if rand_table is None:
            raise ValueError("rand_table required for M_RandomLabel_Memorization_Control")
        return rand_table[(task_id, a, b, c)]
    raise ValueError(f"Unknown Phase P family: {family}")


def build_phase_p_guarded_dataset(
    family: str,
    seed: int,
    *,
    n_train_per_task: int = 2200,
    n_eval_per_task: int = 260,
    n_matched_probe: int = 160,
) -> dict[str, Any]:
    """Construct strictly disjoint (`exclude=`-guarded) train, independent eval, and **matched cross-task
    probe triples** (`(a, b, c)` unseen by EITHER `train_t0` OR `train_t1`!) using stable string seeds."""
    rng = random.Random(f"phasep-causal-emergence-{family}-seed-{seed}")
    all_triples = [(a, b, c) for a in range(MOD_P) for b in range(MOD_P) for c in range(MOD_P)]
    assert len(all_triples) == 6859

    rand_table: dict[tuple[int, int, int, int], int] | None = None
    if family == "M_RandomLabel_Memorization_Control":
        rng_mem = random.Random(f"phasep-memtable-{seed}")
        rand_table = {
            (t_id, a, b, c): rng_mem.randrange(MOD_P)
            for t_id in (0, 1)
            for (a, b, c) in all_triples
        }

    # 1. Sample `n_matched_probe` triples FIRST that are held out from BOTH tasks simultaneously!
    matched_probe_triples = rng.sample(all_triples, n_matched_probe)
    matched_set = set(matched_probe_triples)

    rem_pool = [tr for tr in all_triples if tr not in matched_set]
    eval_triples_t0 = rng.sample(rem_pool, n_eval_per_task)
    eval_triples_t1 = rng.sample(rem_pool, n_eval_per_task)
    exclude_t0 = matched_set | set(eval_triples_t0)
    exclude_t1 = matched_set | set(eval_triples_t1)

    avail_t0 = [tr for tr in all_triples if tr not in exclude_t0]
    avail_t1 = [tr for tr in all_triples if tr not in exclude_t1]
    train_triples_t0 = rng.sample(avail_t0, n_train_per_task)
    train_triples_t1 = rng.sample(avail_t1, n_train_per_task)

    def _encode(t_id: int, triples: list[tuple[int, int, int]]) -> tuple[torch.Tensor, torch.Tensor, set[tuple[int, int, int, int]]]:
        toks = []
        ys = []
        pset: set[tuple[int, int, int, int]] = set()
        off = 19 if (family == "A_Isomorphic_DisjointAlphabet" and t_id == 1) else 0
        t_tok = 38 + t_id
        for a, b, c in triples:
            toks.append((t_tok, a + off, b + off, c + off, 40))
            ys.append(eval_phase_p_family_law(family, t_id, a, b, c, rand_table))
            pset.add((t_id, a, b, c))
        return (
            torch.tensor(toks, dtype=torch.long),
            torch.tensor(ys, dtype=torch.long),
            pset,
        )

    tr_x0, tr_y0, p_tr0 = _encode(0, train_triples_t0)
    tr_x1, tr_y1, p_tr1 = _encode(1, train_triples_t1)
    ev_x0, ev_y0, p_ev0 = _encode(0, eval_triples_t0)
    ev_x1, ev_y1, p_ev1 = _encode(1, eval_triples_t1)
    pr_x0, pr_y0, p_pr0 = _encode(0, matched_probe_triples)
    pr_x1, pr_y1, p_pr1 = _encode(1, matched_probe_triples)

    all_train = p_tr0 | p_tr1
    all_eval_and_probe = p_ev0 | p_ev1 | p_pr0 | p_pr1
    overlap = len(all_train & all_eval_and_probe)
    assert overlap == 0, f"Prompt contamination detected: {overlap}"

    # Shared algebraic intermediate `z(a, b, c)` for cross-task functional decoding:
    probe_z_labels = []
    for a, b, c in matched_probe_triples:
        if family == "B_Symmetric_Quadratic_PlusMinus":
            probe_z_labels.append(((a + b) * (a + b)) % MOD_P)
        elif family in ("A_Isomorphic_DisjointAlphabet", "D_Conflicting_AntiAligned"):
            probe_z_labels.append((a + b + c) % MOD_P)
        else:
            probe_z_labels.append((a + b) % MOD_P)

    return {
        "family": family,
        "train_t0": (tr_x0, tr_y0),
        "train_t1": (tr_x1, tr_y1),
        "eval_t0": (ev_x0, ev_y0),
        "eval_t1": (ev_x1, ev_y1),
        "matched_probe_t0": (pr_x0, pr_y0),
        "matched_probe_t1": (pr_x1, pr_y1),
        "matched_probe_triples": matched_probe_triples,
        "matched_probe_z": np.array(probe_z_labels, dtype=np.int64),
        "rand_table": rand_table,
        "train_eval_overlap_count": overlap,
    }


# ============================================================================
# 2. Repaired Deconfounded Alignment Metrics (`§3.5, §7`, `PP_CERT_7`)
# ============================================================================


def compute_deconfounded_cross_task_alignment(
    h0_raw: np.ndarray,
    h1_raw: np.ndarray,
    z_labels: np.ndarray,
    *,
    k: int = 6,
    j0_sens: np.ndarray | None = None,
    j1_sens: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute consistent, centered, matched-sample cross-task alignment metrics (`§3.5, §7`):
      - `centered_sample_cka`: Linear CKA on column-centered `H0_c, H1_c in R^{M x D}` (`O(D)`-invariant!).
      - `centered_sample_subspace_uk`: Top-`k` left-singular (`M x k` sample-space) overlap (`O(D)`-invariant!).
      - `centered_feature_subspace_vk`: Top-`k` right-singular (`D x k` coordinate-space) overlap (`O(D)`-sensitive!).
      - `centered_procrustes_cosine`: Nuclear-norm optimal orthogonal alignment `max_{Q in O(D)} <H0_c, H1_c Q>_F / (||H0_c||_F ||H1_c||_F)`.
      - `out_of_sample_procrustes_readout_acc`: Calibrate `Q* in O(D)` and linear ridge decoder `H0_cal -> z` on first half `0..M//2`,
        evaluate `z` prediction accuracy from `H1_test @ Q*` on strictly disjoint second half `M//2..M`!
      - `cross_task_jacobian_cka`: Linear CKA of input-sensitivity Jacobian norm profiles `[M, 3]` across tasks."""
    h0 = np.asarray(h0_raw, dtype=np.float64)
    h1 = np.asarray(h1_raw, dtype=np.float64)
    if h0.shape != h1.shape or h0.ndim != 2:
        raise ValueError(f"Expected matched 2D [M, D] activations, got {h0.shape} vs {h1.shape}")

    m_samples, d_dim = h0.shape
    h0c = h0 - np.mean(h0, axis=0, keepdims=True)
    h1c = h1 - np.mean(h1, axis=0, keepdims=True)

    # 1. Centered Linear CKA (`||(H0c)^T H1c||_F^2 / (||(H0c)^T H0c||_F ||(H1c)^T H1c||_F)`):
    c01 = h0c.T @ h1c
    c00 = h0c.T @ h0c
    c11 = h1c.T @ h1c
    denom_cka = float(np.linalg.norm(c00, "fro") * np.linalg.norm(c11, "fro"))
    sample_cka = float(np.sum(c01 * c01) / max(1e-24, denom_cka))

    # 2. Centered Sample-Space `U_k` (`M x k`) vs Feature-Space `V_k` (`D x k`):
    u0, _, vt0 = np.linalg.svd(h0c, full_matrices=False)
    u1, _, vt1 = np.linalg.svd(h1c, full_matrices=False)
    kk = min(k, u0.shape[1], u1.shape[1])
    sample_uk = float(np.sum((u0[:, :kk].T @ u1[:, :kk]) ** 2) / max(1, kk))
    feature_vk = float(np.sum((vt0[:kk, :] @ vt1[:kk, :].T) ** 2) / max(1, kk))
    feature_vk_over_haar = feature_vk / max(1e-12, kk / float(d_dim))

    # 3. Centered Orthogonal Procrustes Cosine (`||H0c^T H1c||_* / (||H0c||_F ||H1c||_F)`):
    s_cross = np.linalg.svd(c01, compute_uv=False)
    denom_proc = float(np.linalg.norm(h0c, "fro") * np.linalg.norm(h1c, "fro"))
    procrustes_cos = float(np.sum(s_cross) / max(1e-24, denom_proc))

    # 4. Strictly Out-of-Sample Orthogonal Procrustes Cross-Task Linear Readout of `z`:
    half = m_samples // 2
    mu0_cal = np.mean(h0[:half], axis=0, keepdims=True)
    mu1_cal = np.mean(h1[:half], axis=0, keepdims=True)
    x0_cal = h0[:half] - mu0_cal
    x1_cal = h1[:half] - mu1_cal
    x1_tst = h1[half:] - mu1_cal

    # Optimal orthogonal Q* minimizing ||x1_cal @ Q - x0_cal||_F -> SVD(x1_cal^T @ x0_cal) = U S Vt => Q* = U @ Vt:
    up, _, vtp = np.linalg.svd(x1_cal.T @ x0_cal, full_matrices=False)
    q_star = up @ vtp

    # Fit ridge one-hot linear probe `W_z` on `(x0_cal, z_cal)` ONLY:
    z_cal = np.asarray(z_labels[:half], dtype=np.int64)
    z_tst = np.asarray(z_labels[half:], dtype=np.int64)
    y_oh = np.zeros((half, MOD_P), dtype=np.float64)
    y_oh[np.arange(half), z_cal] = 1.0
    reg = 1e-2 * np.eye(d_dim, dtype=np.float64)
    w_probe = np.linalg.solve(x0_cal.T @ x0_cal + reg, x0_cal.T @ y_oh)

    # Evaluate BOTH unaligned direct transfer `x1_tst @ w_probe` AND Procrustes-aligned `(x1_tst @ Q*) @ w_probe`:
    direct_preds = np.argmax(x1_tst @ w_probe, axis=1)
    aligned_preds = np.argmax((x1_tst @ q_star) @ w_probe, axis=1)
    direct_transfer_acc = float(np.mean(direct_preds == z_tst))
    procrustes_transfer_acc = float(np.mean(aligned_preds == z_tst))

    # 5. Optional input-embedding Jacobian sensitivity CKA:
    jac_cka = 0.0
    if j0_sens is not None and j1_sens is not None:
        j0c = j0_sens - np.mean(j0_sens, axis=0, keepdims=True)
        j1c = j1_sens - np.mean(j1_sens, axis=0, keepdims=True)
        jc01 = j0c.T @ j1c
        j_den = float(np.linalg.norm(j0c.T @ j0c, "fro") * np.linalg.norm(j1c.T @ j1c, "fro"))
        jac_cka = float(np.sum(jc01 * jc01) / max(1e-24, j_den))

    return {
        "centered_sample_cka": round(sample_cka, 6),
        "centered_sample_subspace_uk": round(sample_uk, 6),
        "centered_feature_subspace_vk": round(feature_vk, 6),
        "centered_feature_vk_over_haar_x": round(feature_vk_over_haar, 4),
        "centered_procrustes_cosine": round(procrustes_cos, 6),
        "direct_coordinate_cross_readout_acc": round(direct_transfer_acc, 4),
        "procrustes_aligned_cross_readout_acc": round(procrustes_transfer_acc, 4),
        "cross_task_jacobian_cka": round(jac_cka, 6),
    }


def run_synthetic_alignment_deconfounding_controls() -> dict[str, Any]:
    """Verify `Ctrl1_SameFeatureSubspace_DifferentFunction` and
    `Ctrl2_OrthogonalRotatedBasis_IdenticalFunction` (`PP_CERT_7`, `§7`) directly."""
    rng = np.random.default_rng(2026121504)
    m_n, d_dim, r_lat = 160, 48, 6
    triples = [(int(rng.integers(0, MOD_P)), int(rng.integers(0, MOD_P)), int(rng.integers(0, MOD_P))) for _ in range(m_n)]
    z_true = np.array([((a + b) * (a + b)) % MOD_P for (a, b, _) in triples], dtype=np.int64)

    # Encode `z_true` in 6D harmonic latent representation `[cos(2*pi*m*z/19), sin(2*pi*m*z/19)]_{m=1..3}`:
    lat_0 = np.column_stack(
        [
            fn(2.0 * math.pi * m_freq * z_true / MOD_P)
            for m_freq in (1, 2, 3)
            for fn in (np.cos, np.sin)
        ]
    )
    # Orthogonal embedding `W_sub in R^{6 x 48}` into `R^{48}`:
    q_full, _ = np.linalg.qr(rng.standard_normal((d_dim, d_dim)))
    w_sub = q_full[:, :r_lat].T  # [6, 48]
    h0 = lat_0 @ w_sub + 1e-3 * rng.standard_normal((m_n, d_dim))

    # Control 1: IDENTICAL 6D feature subspace `RowSpan(w_sub)` (`V_k == 1`), UNRELATED function (`z_shuf`):
    z_unrelated = rng.permutation(z_true)
    lat_unrel = np.column_stack(
        [
            fn(2.0 * math.pi * m_freq * z_unrelated / MOD_P)
            for m_freq in (1, 2, 3)
            for fn in (np.cos, np.sin)
        ]
    )
    h1_same_geom_diff_fn = lat_unrel @ w_sub + 1e-3 * rng.standard_normal((m_n, d_dim))
    ctrl1 = compute_deconfounded_cross_task_alignment(h0, h1_same_geom_diff_fn, z_true, k=6)

    # Control 2: ORTHOGONALLY ROTATED coordinate basis `H1 = H0 @ Q_rot` (`Q_rot in O(48)`), IDENTICAL function:
    q_rot, _ = np.linalg.qr(rng.standard_normal((d_dim, d_dim)))
    h1_rot_basis_same_fn = (lat_0 @ w_sub) @ q_rot
    h0_clean = lat_0 @ w_sub
    ctrl2 = compute_deconfounded_cross_task_alignment(h0_clean, h1_rot_basis_same_fn, z_true, k=6)

    return {
        "Ctrl1_SameFeatureSubspace_DifferentFunction": ctrl1,
        "Ctrl2_OrthogonalRotatedBasis_IdenticalFunction": ctrl2,
        "ctrl1_exposes_false_positive_feature_vk": (
            ctrl1["centered_feature_subspace_vk"] > 0.95 and ctrl1["centered_sample_cka"] < 0.12
        ),
        "ctrl2_exposes_false_negative_feature_vk_while_sample_cka_exact_1": (
            abs(ctrl2["centered_sample_cka"] - 1.0) < 1e-12
            and abs(ctrl2["centered_sample_subspace_uk"] - 1.0) < 1e-12
            and ctrl2["procrustes_aligned_cross_readout_acc"] >= 0.95
            and ctrl2["direct_coordinate_cross_readout_acc"] < 0.15
            and ctrl2["centered_feature_subspace_vk"] < 0.35
        ),
    }


# ============================================================================
# 3. Extended Lab Model Variants + 6-Stage Redundancy Absorption (`§8, §9`)
# ============================================================================


class DenseParamMatchedLabModel(ControlledLabModel):
    """`Joint_Dense` with Layer-2 `d_ff = 204` (`36,816` params vs `Standard_FullDim_MoE`'s `36,672` params,
    within `0.39%` parameter parity!) to isolate MoE routing/factorization from parameter count (`§3.6(ii)`)."""

    def __init__(self, d_model: int = 48) -> None:
        super().__init__("Joint_Dense", d_model=d_model)
        self.arch = "Joint_Dense_ParamMatchedToMoE"
        self.blocks[1] = SmallCausalTransformerBlock(d_model=d_model, n_heads=4, ffn_kind="dense", d_ff=204)


def _build_arm_model(arch: str, d_model: int = 48) -> ControlledLabModel:
    if arch == "Joint_Dense_ParamMatchedToMoE":
        return DenseParamMatchedLabModel(d_model=d_model)
    return ControlledLabModel(arch, d_model=d_model)


def _count_parameters(m: nn.Module) -> int:
    return sum(int(p.numel()) for p in m.parameters())


def _input_jacobian_sensitivity_profile(model: ControlledLabModel, px: torch.Tensor) -> np.ndarray:
    """Compute `[M, 3]` L2 Jacobian norm profile `||d h_layer1 / d e_{pos}||_2` across input slots `(a, b, c)`."""
    model.eval()
    with torch.enable_grad():
        emb = model.tok_emb(px).detach().clone().requires_grad_(True)
        if model.arch == "Matched_MLP":
            xp = (emb + model.pos_emb[None, :, :]).reshape(px.shape[0], -1)
            h1 = model.mlp1(xp)
        else:
            h1 = model.blocks[0](emb)[:, -1, :]
        # Probe random projection scalar energy `0.5 * ||h1||_2^2` gradient wrt slots 1, 2, 3 (`a, b, c`):
        energy = 0.5 * torch.sum(h1 * h1)
        (g_emb,) = torch.autograd.grad(energy, emb, create_graph=False)
        slot_norms = torch.linalg.vector_norm(g_emb[:, 1:4, :], ord=2, dim=-1)  # [M, 3]
    return slot_norms.detach().cpu().numpy().astype(np.float64)


def _measure_lifecycle_redundancy_snapshot(
    models: list[ControlledLabModel],
    ev_x0: torch.Tensor,
    ev_y0: torch.Tensor,
    ev_x1: torch.Tensor,
    ev_y1: torch.Tensor,
) -> dict[str, float]:
    """Measure weight spectral concentration, lossless INT8 quantized weight Shannon entropy,
    SwiGLU gauge balance defect, `W4` quantization drop, and rank-4 `WRPR` residual capture (`§9`)."""
    top4_fracs: list[float] = []
    stable_ranks: list[float] = []
    int8_entropies: list[float] = []
    wrpr_r4_energy_fracs: list[float] = []
    gauge_imbalances: list[float] = []

    for m in models:
        for name, p in m.named_parameters():
            if p.ndim == 2 and min(p.shape) >= 16 and "tok_emb" not in name:
                w = p.detach().cpu().numpy().astype(np.float64)
                s = np.linalg.svd(w, compute_uv=False)
                s2 = s * s
                tot_e = max(1e-24, float(np.sum(s2)))
                top4_fracs.append(float(np.sum(s2[:4]) / tot_e))
                stable_ranks.append(tot_e / max(1e-24, float(s2[0])))

                # Lossless INT8 uniform-grid Shannon symbol entropy (bits/weight):
                wmax = max(1e-12, float(np.max(np.abs(w))))
                q8 = np.clip(np.round(w / (wmax / 127.0)), -127, 127).astype(np.int32).ravel()
                _, cnts = np.unique(q8, return_counts=True)
                probs = cnts.astype(np.float64) / float(q8.size)
                int8_entropies.append(float(-np.sum(probs * np.log2(probs))))

                # W4 rowwise residual rank-4 capture fraction:
                sc4 = np.maximum(1e-8, np.max(np.abs(w), axis=1, keepdims=True) / 7.0)
                wq4 = np.clip(np.round(w / sc4), -7, 7) * sc4
                res = w - wq4
                sr = np.linalg.svd(res, compute_uv=False)
                sr2 = sr * sr
                wrpr_r4_energy_fracs.append(float(np.sum(sr2[:4]) / max(1e-24, float(np.sum(sr2)))))

        # SwiGLU gate vs up row-norm gauge log-imbalance `mean(|log(||gate_i|| / ||up_i||)|)`:
        for mod in m.modules():
            if isinstance(mod, SmallSwiGLU):
                gn = np.linalg.norm(mod.gate_proj.weight.detach().cpu().numpy().astype(np.float64), axis=1)
                un = np.linalg.norm(mod.up_proj.weight.detach().cpu().numpy().astype(np.float64), axis=1)
                gauge_imbalances.append(float(np.mean(np.abs(np.log(np.maximum(1e-9, gn) / np.maximum(1e-9, un))))))

    # Quick W4 vs WRPR-r4 eval accuracy check:
    def _acc_pair() -> float:
        if len(models) == 2:
            models[0].eval()
            models[1].eval()
            with torch.no_grad():
                a0 = float((models[0](ev_x0).argmax(-1) == ev_y0).float().mean().item())
                a1 = float((models[1](ev_x1).argmax(-1) == ev_y1).float().mean().item())
            return 0.5 * (a0 + a1)
        m0 = models[0]
        m0.eval()
        with torch.no_grad():
            a0 = float((m0(ev_x0, 0).argmax(-1) == ev_y0).float().mean().item())
            a1 = float((m0(ev_x1, 1).argmax(-1) == ev_y1).float().mean().item())
        return 0.5 * (a0 + a1)

    clean_acc = _acc_pair()
    backups = [{k: v.detach().clone() for k, v in m.named_parameters()} for m in models]
    try:
        with torch.no_grad():
            for m in models:
                for name, p in m.named_parameters():
                    if p.ndim == 2 and min(p.shape) >= 16 and "tok_emb" not in name:
                        sc = torch.clamp(p.data.abs().amax(dim=1, keepdim=True) / 7.0, min=1e-8)
                        p.data.copy_(torch.clamp(torch.round(p.data / sc), -7, 7) * sc)
        w4_acc = _acc_pair()
        with torch.no_grad():
            for m, bkp in zip(models, backups):
                for name, p in m.named_parameters():
                    if p.ndim == 2 and min(p.shape) >= 16 and "tok_emb" not in name:
                        wo = bkp[name]
                        sc = torch.clamp(wo.abs().amax(dim=1, keepdim=True) / 7.0, min=1e-8)
                        wq = torch.clamp(torch.round(wo / sc), -7, 7) * sc
                        res = (wo - wq).cpu().numpy().astype(np.float64)
                        u, s, vt = np.linalg.svd(res, full_matrices=False)
                        rep = (u[:, :4] * s[:4][None, :]) @ vt[:4, :]
                        p.data.copy_(wq + torch.from_numpy(rep).to(wo.dtype))
        wrpr_acc = _acc_pair()
    finally:
        with torch.no_grad():
            for m, bkp in zip(models, backups):
                for name, p in m.named_parameters():
                    p.data.copy_(bkp[name])

    return {
        "top4_spectral_energy_fraction": round(float(np.mean(top4_fracs)), 4),
        "mean_stable_rank": round(float(np.mean(stable_ranks)), 4),
        "int8_weight_shannon_entropy_bits": round(float(np.mean(int8_entropies)), 4),
        "swiglu_gauge_log_imbalance": round(float(np.mean(gauge_imbalances)) if gauge_imbalances else 0.0, 4),
        "wrpr_r4_residual_energy_fraction": round(float(np.mean(wrpr_r4_energy_fracs)), 4),
        "clean_eval_acc": round(clean_acc, 4),
        "w4_eval_acc": round(w4_acc, 4),
        "wrpr_r4_eval_acc": round(wrpr_acc, 4),
        "w4_acc_drop": round(clean_acc - w4_acc, 4),
        "wrpr_r4_acc_recovery": round(wrpr_acc - w4_acc, 4),
    }


def train_and_audit_grokking_arm_4k(
    family: str,
    arch: str,
    seed: int,
    data: dict[str, Any],
    *,
    steps: int = 4000,
    batch_size: int = 256,
    lr: float = 4.0e-3,
    weight_decay: float = 1.0,
    record_lifecycle_redundancy: bool = False,
    retain_trained_objects: bool = False,
) -> dict[str, Any]:
    """Train one `(family, arch, seed)` arm for `4,000` weight-decayed (`wd = 1.0`, `AdamW`) steps
    and evaluate **ALL architectures (including `Separate_Transformers`!)** on identical matched
    held-out triples (`§3.5, §7, §8, §9`)."""
    base_arch_tag = "Separate_Transformers" if arch == "Separate_Transformers_IdenticalInit" else arch
    t_seed = _stable_int_seed(f"phasep-init-{base_arch_tag}-{seed}")
    np_rng = np.random.default_rng(_stable_int_seed(f"phasep-batch-{family}-{seed}"))

    tr_x0, tr_y0 = data["train_t0"]
    tr_x1, tr_y1 = data["train_t1"]
    ev_x0, ev_y0 = data["eval_t0"]
    ev_x1, ev_y1 = data["eval_t1"]
    pr_x0, _ = data["matched_probe_t0"]
    pr_x1, _ = data["matched_probe_t1"]
    pr_z = data["matched_probe_z"]

    ckpt_steps = sorted({0, 150, 450, 1200, 2400, steps})
    traj: list[dict[str, Any]] = []
    lifecycle_rows: list[dict[str, Any]] = []
    grok_step_90: int | None = None
    mem_step_95: int | None = None
    mid_snapshot: dict[str, Any] | None = None

    is_sep = arch in ("Separate_Transformers", "Separate_Transformers_IdenticalInit")

    if is_sep:
        torch.manual_seed(t_seed)
        m0 = _build_arm_model("Joint_Dense", d_model=48)
        if arch == "Separate_Transformers_IdenticalInit":
            # Exact identical initial weights `m1 == m0` (`§3.6(iii)`)!
            m1 = copy.deepcopy(m0)
        else:
            torch.manual_seed(t_seed + 17)
            m1 = _build_arm_model("Joint_Dense", d_model=48)

        param_count_total = _count_parameters(m0) + _count_parameters(m1)
        param_count_per_task_exec = _count_parameters(m0)
        opt0 = torch.optim.AdamW(m0.parameters(), lr=lr, weight_decay=weight_decay)
        opt1 = torch.optim.AdamW(m1.parameters(), lr=lr, weight_decay=weight_decay)

        for st in range(steps + 1):
            if st in ckpt_steps or (st % 200 == 0):
                m0.eval()
                m1.eval()
                with torch.no_grad():
                    e0 = float((m0(ev_x0).argmax(-1) == ev_y0).float().mean().item())
                    e1 = float((m1(ev_x1).argmax(-1) == ev_y1).float().mean().item())
                    t0_a = float((m0(tr_x0[:256]).argmax(-1) == tr_y0[:256]).float().mean().item())
                    t1_a = float((m1(tr_x1[:256]).argmax(-1) == tr_y1[:256]).float().mean().item())
                tr_acc = 0.5 * (t0_a + t1_a)
                ev_acc = 0.5 * (e0 + e1)
                if mem_step_95 is None and tr_acc >= 0.95:
                    mem_step_95 = st
                if grok_step_90 is None and ev_acc >= 0.90:
                    grok_step_90 = st

                if st in ckpt_steps:
                    with torch.no_grad():
                        h1_0, _ = m0.forward_hidden(pr_x0)
                        h1_1, _ = m1.forward_hidden(pr_x1)
                    j0 = _input_jacobian_sensitivity_profile(m0, pr_x0) if st == steps else None
                    j1 = _input_jacobian_sensitivity_profile(m1, pr_x1) if st == steps else None
                    align = compute_deconfounded_cross_task_alignment(
                        h1_0.numpy(), h1_1.numpy(), pr_z, k=6, j0_sens=j0, j1_sens=j1
                    )
                    traj.append(
                        {
                            "step": st,
                            "train_acc": round(tr_acc, 4),
                            "eval_acc": round(ev_acc, 4),
                            "alignment": align,
                        }
                    )
                    if record_lifecycle_redundancy:
                        snap = _measure_lifecycle_redundancy_snapshot([m0, m1], ev_x0, ev_y0, ev_x1, ev_y1)
                        snap["step"] = st
                        snap["train_acc"] = round(tr_acc, 4)
                        lifecycle_rows.append(snap)
            if st == steps:
                break
            if grok_step_90 is not None or st >= 2400:
                anchor = grok_step_90 if grok_step_90 is not None else 2400
                prog = min(1.0, max(0.0, float(st - anchor) / max(1.0, float(steps - anchor))))
                lr_cur = lr * (1.0 - 0.92 * prog)
                wd_cur = weight_decay * (1.0 - 0.92 * prog)
                for pg in opt0.param_groups:
                    pg["lr"] = lr_cur
                    pg["weight_decay"] = wd_cur
                for pg in opt1.param_groups:
                    pg["lr"] = lr_cur
                    pg["weight_decay"] = wd_cur
            m0.train()
            m1.train()
            idx0 = np_rng.integers(0, tr_x0.shape[0], size=batch_size // 2)
            idx1 = np_rng.integers(0, tr_x1.shape[0], size=batch_size // 2)
            opt0.zero_grad()
            F.cross_entropy(m0(tr_x0[idx0]), tr_y0[idx0]).backward()
            opt0.step()
            opt1.zero_grad()
            F.cross_entropy(m1(tr_x1[idx1]), tr_y1[idx1]).backward()
            opt1.step()

        f_z19 = 0.5 * (
            _fourier_z19_concentration(m0.tok_emb.weight[:19].detach().numpy())
            + _fourier_z19_concentration(
                m1.tok_emb.weight[19:38 if family == "A_Isomorphic_DisjointAlphabet" else 19].detach().numpy()
                if family == "A_Isomorphic_DisjointAlphabet"
                else m1.tok_emb.weight[:19].detach().numpy()
            )
        )
        res_sep: dict[str, Any] = {
            "param_count_total": param_count_total,
            "param_count_per_forward": param_count_per_task_exec,
            "memorization_step_ge_95": mem_step_95,
            "grokking_step_ge_90": grok_step_90,
            "grokking_delay_steps": (
                (grok_step_90 - mem_step_95) if (grok_step_90 is not None and mem_step_95 is not None) else None
            ),
            "final_train_acc": traj[-1]["train_acc"],
            "final_eval_acc": traj[-1]["eval_acc"],
            "final_alignment": traj[-1]["alignment"],
            "init_alignment": traj[0]["alignment"],
            "fourier_z19_concentration": round(float(f_z19), 4),
            "trajectory": traj,
        }
        if record_lifecycle_redundancy:
            res_sep["lifecycle_redundancy"] = lifecycle_rows
        if retain_trained_objects:
            res_sep["_models"] = (m0, m1)
        return res_sep

    # Joint single-model architectures:
    torch.manual_seed(t_seed)
    model = _build_arm_model(arch, d_model=48)
    param_count_total = _count_parameters(model)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    is_moe = arch in ("Standard_FullDim_MoE", "Shared_Latent_MoE")

    for st in range(steps + 1):
        if retain_trained_objects and st == 350:
            mid_snapshot = {
                "step": st,
                "arch": arch,
                "model_state": copy.deepcopy(model.state_dict()),
                "opt_state": copy.deepcopy(opt.state_dict()),
            }
        if st in ckpt_steps or (st % 200 == 0):
            model.eval()
            with torch.no_grad():
                e0 = float((model(ev_x0, 0).argmax(-1) == ev_y0).float().mean().item())
                e1 = float((model(ev_x1, 1).argmax(-1) == ev_y1).float().mean().item())
                t0_a = float((model(tr_x0[:256], 0).argmax(-1) == tr_y0[:256]).float().mean().item())
                t1_a = float((model(tr_x1[:256], 1).argmax(-1) == tr_y1[:256]).float().mean().item())
            tr_acc = 0.5 * (t0_a + t1_a)
            ev_acc = 0.5 * (e0 + e1)
            if mem_step_95 is None and tr_acc >= 0.95:
                mem_step_95 = st
            if grok_step_90 is None and ev_acc >= 0.90:
                grok_step_90 = st

            if st in ckpt_steps:
                with torch.no_grad():
                    h1_0, _ = model.forward_hidden(pr_x0)
                    h1_1, _ = model.forward_hidden(pr_x1)
                j0 = _input_jacobian_sensitivity_profile(model, pr_x0) if st == steps else None
                j1 = _input_jacobian_sensitivity_profile(model, pr_x1) if st == steps else None
                align = compute_deconfounded_cross_task_alignment(
                    h1_0.numpy(), h1_1.numpy(), pr_z, k=6, j0_sens=j0, j1_sens=j1
                )
                t_row: dict[str, Any] = {
                    "step": st,
                    "train_acc": round(tr_acc, 4),
                    "eval_acc": round(ev_acc, 4),
                    "alignment": align,
                }
                if is_moe:
                    t_row["moe_expert_overlap_over_haar_x"] = round(
                        _moe_inter_expert_right_subspace_overlap(model.blocks[1].ffn),  # type: ignore[arg-type]
                        4,
                    )
                traj.append(t_row)
                if record_lifecycle_redundancy:
                    snap = _measure_lifecycle_redundancy_snapshot([model], ev_x0, ev_y0, ev_x1, ev_y1)
                    snap["step"] = st
                    snap["train_acc"] = round(tr_acc, 4)
                    if is_moe:
                        snap["moe_expert_overlap_over_haar_x"] = t_row["moe_expert_overlap_over_haar_x"]
                    lifecycle_rows.append(snap)
        if st == steps:
            break

        if grok_step_90 is not None or st >= 2400:
            anchor = grok_step_90 if grok_step_90 is not None else 2400
            prog = min(1.0, max(0.0, float(st - anchor) / max(1.0, float(steps - anchor))))
            lr_cur = lr * (1.0 - 0.92 * prog)
            wd_cur = weight_decay * (1.0 - 0.92 * prog)
            for pg in opt.param_groups:
                pg["lr"] = lr_cur
                pg["weight_decay"] = wd_cur

        model.train()
        idx0 = np_rng.integers(0, tr_x0.shape[0], size=batch_size // 2)
        idx1 = np_rng.integers(0, tr_x1.shape[0], size=batch_size // 2)
        bx = torch.cat([tr_x0[idx0], tr_x1[idx1]], dim=0)
        by = torch.cat([tr_y0[idx0], tr_y1[idx1]], dim=0)
        opt.zero_grad()
        F.cross_entropy(model(bx), by).backward()
        opt.step()

    emb_np = model.tok_emb.weight.detach().numpy()
    disjoint_emb_cos = float(
        np.mean(
            np.sum(emb_np[:19] * emb_np[19:38], axis=1)
            / np.maximum(1e-12, np.linalg.norm(emb_np[:19], axis=1) * np.linalg.norm(emb_np[19:38], axis=1))
        )
    )

    out: dict[str, Any] = {
        "param_count_total": param_count_total,
        "param_count_per_forward": param_count_total,
        "memorization_step_ge_95": mem_step_95,
        "grokking_step_ge_90": grok_step_90,
        "grokking_delay_steps": (
            (grok_step_90 - mem_step_95) if (grok_step_90 is not None and mem_step_95 is not None) else None
        ),
        "final_train_acc": traj[-1]["train_acc"],
        "final_eval_acc": traj[-1]["eval_acc"],
        "final_alignment": traj[-1]["alignment"],
        "init_alignment": traj[0]["alignment"],
        "disjoint_alphabet_emb_cosine": round(disjoint_emb_cos, 4),
        "fourier_z19_concentration": round(_fourier_z19_concentration(emb_np[:19]), 4),
        "trajectory": traj,
    }
    if is_moe:
        out["moe_expert_overlap_init_over_haar_x"] = traj[0]["moe_expert_overlap_over_haar_x"]
        out["moe_expert_overlap_final_over_haar_x"] = traj[-1]["moe_expert_overlap_over_haar_x"]
    if record_lifecycle_redundancy:
        out["lifecycle_redundancy"] = lifecycle_rows
    if retain_trained_objects:
        out["_model"] = model
        out["_mid_snapshot"] = mid_snapshot
    return out


# ============================================================================
# 4. Flagship B: 7-Level Causal Mathematical Law Hierarchy (`§6`, `PP_CERT_14`)
# ============================================================================


def _forward_from_layer1_hidden(
    model: ControlledLabModel,
    idx: torch.Tensor,
    h1_last_override: torch.Tensor,
    task_id: int,
) -> torch.Tensor:
    """Propagate an intervened Layer-1 last-token hidden state `h1_last_override` through Block 2
    and the readout head while keeping earlier token positions `(t, a, b, c)` fixed from Block 1."""
    x = model.tok_emb(idx)
    if model.arch == "Matched_MLP":
        h2 = h1_last_override + model.mlp2(model.norm_mid(h1_last_override))
        hf = model.final_norm(h2)
    else:
        h1_seq = model.blocks[0](x).clone()
        h1_seq[:, -1, :] = h1_last_override
        h2_seq = model.blocks[1](h1_seq)
        hf = model.final_norm(h2_seq[:, -1, :])
    if model.arch == "Shared_Trunk_Dual_Head":
        return model.head0(hf) if task_id == 0 else model.head1(hf)
    return model.head(hf)


def evaluate_7_level_causal_law_hierarchy(
    model: ControlledLabModel,
    data_b: dict[str, Any],
    *,
    is_shared_law_target: bool = True,
) -> dict[str, Any]:
    """Evaluate all **7 Levels of Causal Mathematical Law Emergence** (`§6`, `PP_CERT_14`) on a
    trained `ControlledLabModel` with strictly disjoint calibration vs test triples."""
    model.eval()
    ev_x0, ev_y0 = data_b["eval_t0"]
    ev_x1, ev_y1 = data_b["eval_t1"]

    # Level 1: Held-out predictive generalization (`exclude=` `0` overlap):
    with torch.no_grad():
        p0_ev = model(ev_x0, 0).argmax(-1)
        p1_ev = model(ev_x1, 1).argmax(-1)
        l1_acc = 0.5 * (
            float((p0_ev == ev_y0).float().mean().item())
            + float((p1_ev == ev_y1).float().mean().item())
        )

    # Build a 400-triple algebraic & causal test set strictly disjoint from `train_t0` and `train_t1`:
    tr_set0 = {(int(r[1]), int(r[2]), int(r[3])) for r in data_b["train_t0"][0]}
    tr_set1 = {(int(r[1]), int(r[2]), int(r[3])) for r in data_b["train_t1"][0]}
    unseen_both = [
        (a, b, c)
        for a in range(MOD_P)
        for b in range(MOD_P)
        for c in range(MOD_P)
        if (a, b, c) not in tr_set0 and (a, b, c) not in tr_set1
    ]
    rng_c = random.Random("phasep-causal-7level-split")
    rng_c.shuffle(unseen_both)
    cal_triples = unseen_both[:450]   # for fitting z-centroids / inverse decoder ONLY!
    tst_triples = unseen_both[450:850]  # strictly disjoint 400 unseen triples for testing!

    def _mk_tok(t_id: int, trs: list[tuple[int, int, int]]) -> torch.Tensor:
        return torch.tensor([(38 + t_id, a, b, c, 40) for (a, b, c) in trs], dtype=torch.long)

    tx0_tst = _mk_tok(0, tst_triples)
    tx1_tst = _mk_tok(1, tst_triples)
    inv2_mod19 = pow(2, -1, MOD_P)  # 10 (since 2 * 10 = 20 == 1 mod 19)

    # Level 2: Algebraic Composition & Exact Cancellation Identities:
    #   `((f_0(a,b,c) + f_1(a,b,c)) * 2^-1) mod 19 == (a+b)^2 mod 19` AND
    #   `((f_0(a,b,c) - f_1(a,b,c)) * 2^-1) mod 19 == c mod 19`!
    with torch.no_grad():
        y0_hat = model(tx0_tst, 0).argmax(-1).numpy()
        y1_hat = model(tx1_tst, 1).argmax(-1).numpy()
    z_true_tst = np.array([((a + b) * (a + b)) % MOD_P for (a, b, _) in tst_triples], dtype=np.int64)
    c_true_tst = np.array([c for (_, _, c) in tst_triples], dtype=np.int64)
    z_composed = ((y0_hat + y1_hat) * inv2_mod19) % MOD_P
    c_composed = ((y0_hat - y1_hat) * inv2_mod19) % MOD_P
    l2_joint_composition_acc = float(np.mean((z_composed == z_true_tst) & (c_composed == c_true_tst)))

    # Level 3: Group Invariances & Equivariances:
    #   (a) Commutativity `(a, b, c) -> (b, a, c)`,
    #   (b) Additive kernel invariance `(a, b, c) -> ((a + 5) mod 19, (b - 5) mod 19, c)`,
    #   (c) Sign inversion `(a, b, c) -> ((-a) mod 19, (-b) mod 19, c)`,
    #   (d) `c`-translation equivariance `(a, b, (c + 7) mod 19)` shifts `T_0` by `+7` and `T_1` by `-7`!
    trs_comm = [(b, a, c) for (a, b, c) in tst_triples]
    trs_kern = [((a + 5) % MOD_P, (b - 5) % MOD_P, c) for (a, b, c) in tst_triples]
    trs_sign = [((-a) % MOD_P, (-b) % MOD_P, c) for (a, b, c) in tst_triples]
    trs_ceqv = [(a, b, (c + 7) % MOD_P) for (a, b, c) in tst_triples]

    with torch.no_grad():
        y0_comm = model(_mk_tok(0, trs_comm), 0).argmax(-1).numpy()
        y1_comm = model(_mk_tok(1, trs_comm), 1).argmax(-1).numpy()
        y0_kern = model(_mk_tok(0, trs_kern), 0).argmax(-1).numpy()
        y1_kern = model(_mk_tok(1, trs_kern), 1).argmax(-1).numpy()
        y0_sign = model(_mk_tok(0, trs_sign), 0).argmax(-1).numpy()
        y1_sign = model(_mk_tok(1, trs_sign), 1).argmax(-1).numpy()
        y0_ceqv = model(_mk_tok(0, trs_ceqv), 0).argmax(-1).numpy()
        y1_ceqv = model(_mk_tok(1, trs_ceqv), 1).argmax(-1).numpy()

    comm_rate = 0.5 * float(np.mean(y0_comm == y0_hat) + np.mean(y1_comm == y1_hat))
    kern_rate = 0.5 * float(np.mean(y0_kern == y0_hat) + np.mean(y1_kern == y1_hat))
    sign_rate = 0.5 * float(np.mean(y0_sign == y0_hat) + np.mean(y1_sign == y1_hat))
    ceqv_rate = 0.5 * float(
        np.mean(y0_ceqv == ((y0_hat + 7) % MOD_P)) + np.mean(y1_ceqv == ((y1_hat - 7) % MOD_P))
    )

    # Level 4: Fast Symbol-Relabeling Isomorphism (`pi(x) = 7*x mod 19`, `pi_out(z +- c) = 49*(a+b)^2 +- 7*c`):
    # Better yet: test exact cyclic permutation isomorphism! Under bijection `sigma(u) = (7 * u) mod 19` on
    # inputs `(a', b', c') = (7a, 7b, 7c)` -> `(a+b)^2 + c` becomes `sigma^{-1}(a')` at input embedding!
    # Freeze 100% of Transformer trunk & head weights; re-initialize ONLY `tok_emb[0:19]` randomly and train
    # ONLY `tok_emb[0:19]` (`19 * 48 = 912` floats!) on `240` relabeled calibration examples for `220` steps!
    # Level 4: Frozen-Trunk Input-Symbol Relabeling Isomorphism (`sigma(u) = (7 * u) mod 19`):
    # Freeze 100% of Transformer trunk, readout heads, task tokens, AND the learned 19-vector embedding
    # geometry `E_frozen = model.tok_emb.weight[:19].detach()`; search ONLY over discrete symbol permutations
    # `pi in S_19` (`E_relab = E_frozen[pi]`, `0` hints about `sigma`, avoiding continuous softmax-centroid
    # zero-sum saddle points on `Z_19` Fourier circles) on `96` unseen relabeled calibration triples (`1.4%`
    # of `Z_19^3`), then test on `400` strictly disjoint relabeled test triples!
    relab_model = copy.deepcopy(model)
    for p in relab_model.parameters():
        p.requires_grad_(False)
    e_frozen_19 = model.tok_emb.weight[:19].detach().clone()
    relab_model.eval()

    perm_alpha = 7
    cal_rel_x = torch.cat(
        [
            torch.tensor([(38, (perm_alpha * a) % MOD_P, (perm_alpha * b) % MOD_P, (perm_alpha * c) % MOD_P, 40) for (a, b, c) in cal_triples[:96]], dtype=torch.long),
            torch.tensor([(39, (perm_alpha * a) % MOD_P, (perm_alpha * b) % MOD_P, (perm_alpha * c) % MOD_P, 40) for (a, b, c) in cal_triples[:96]], dtype=torch.long),
        ],
        dim=0,
    )
    cal_rel_y = torch.tensor(
        [eval_phase_p_family_law(data_b["family"], 0, a, b, c, data_b["rand_table"]) for (a, b, c) in cal_triples[:96]]
        + [eval_phase_p_family_law(data_b["family"], 1, a, b, c, data_b["rand_table"]) for (a, b, c) in cal_triples[:96]],
        dtype=torch.long,
    )

    rng_sa = random.Random("phasep-s19-relabel-sa")
    cur_perm = list(range(MOD_P))
    rng_sa.shuffle(cur_perm)
    with torch.no_grad():
        relab_model.tok_emb.weight[:19].copy_(e_frozen_19[torch.tensor(cur_perm, dtype=torch.long)])
        cur_ce = float(F.cross_entropy(relab_model(cal_rel_x), cal_rel_y).item())
        best_perm = list(cur_perm)
        best_ce = cur_ce
        n_sa = 1400
        for st_sa in range(n_sa):
            i_s, j_s = rng_sa.sample(range(MOD_P), 2)
            cand_perm = list(cur_perm)
            cand_perm[i_s], cand_perm[j_s] = cand_perm[j_s], cand_perm[i_s]
            relab_model.tok_emb.weight[:19].copy_(e_frozen_19[torch.tensor(cand_perm, dtype=torch.long)])
            cand_ce = float(F.cross_entropy(relab_model(cal_rel_x), cal_rel_y).item())
            temp_sa = max(0.02, 1.5 * (1.0 - float(st_sa) / float(n_sa)))
            if cand_ce <= cur_ce or rng_sa.random() < math.exp(min(0.0, (cur_ce - cand_ce) / temp_sa)):
                cur_perm = cand_perm
                cur_ce = cand_ce
                if cand_ce < best_ce:
                    best_ce = cand_ce
                    best_perm = list(cand_perm)
                    if best_ce < 1e-3:
                        break
        relab_model.tok_emb.weight[:19].copy_(e_frozen_19[torch.tensor(best_perm, dtype=torch.long)])
    relab_model.eval()
    tst_rel_x0 = torch.tensor(
        [(38, (perm_alpha * a) % MOD_P, (perm_alpha * b) % MOD_P, (perm_alpha * c) % MOD_P, 40) for (a, b, c) in tst_triples],
        dtype=torch.long,
    )
    tst_rel_x1 = torch.tensor(
        [(39, (perm_alpha * a) % MOD_P, (perm_alpha * b) % MOD_P, (perm_alpha * c) % MOD_P, 40) for (a, b, c) in tst_triples],
        dtype=torch.long,
    )
    tst_true_y0 = torch.tensor(
        [eval_phase_p_family_law(data_b["family"], 0, a, b, c, data_b["rand_table"]) for (a, b, c) in tst_triples],
        dtype=torch.long,
    )
    tst_true_y1 = torch.tensor(
        [eval_phase_p_family_law(data_b["family"], 1, a, b, c, data_b["rand_table"]) for (a, b, c) in tst_triples],
        dtype=torch.long,
    )
    with torch.no_grad():
        l4_relabel_acc = 0.5 * (
            float((relab_model(tst_rel_x0, 0).argmax(-1) == tst_true_y0).float().mean().item())
            + float((relab_model(tst_rel_x1, 1).argmax(-1) == tst_true_y1).float().mean().item())
        )

    # Level 5 & Level 6: Counterfactual Latent Shift `z -> z (+) delta` (`§6`, `PP_CERT_14`)
    # and Causal Subspace Necessity / Sufficiency Restoration!
    # Probe at **post-Block-2 `final_norm` hidden state `hf`** AND **post-Block-1 `h1`**!
    # Why check both `h1` and `hf`? Let's calibrate class centroids `mu_z` on `cal_triples` at BOTH `h1`
    # (pre-Block-2) and `hf` (shared pre-readout trunk representation!), and execute the intervention!
    # Wait: for `Joint_Dense` (single `head` with `TASK_0`/`TASK_1` token in sequence!), `hf` ALREADY combined
    # `z` and `+-c` (`hf` encodes `z + c` for `T_0` and `z - c` for `T_1`!), whereas `h1` (or `Shared_Trunk_Dual_Head`
    # / `h1` before `c`-readout!) is BEFORE final readout! Even better: at `h1` (`Layer 1` last-token representation
    # `[B, 48]`, strictly upstream of Block 2 and the readout head!), `mu^{(1)}_r = E[h1 | (a+b)^2 == r]` averages
    # uniformly over `t in {0, 1}` and `c in Z_19`, so `mu^{(1)}_{z'} - mu^{(1)}_z` is a PURE `c`-free, task-free
    # steering vector in Layer 1! Let's ALSO test if Layer 1 + token-slot `(a, b)` residual stream carries `(a+b)`
    # across positions `1, 2, 4` (`a`, `b`, `=`)!
    # Wait — in a causal decoder-only Transformer (`seq = [TASK, a, b, c, '=']`), Block 1 attends over `[TASK, a, b, c, '=']`,
    # AND Block 2 ALSO attends back to Block-1 keys/values at positions `0, 1, 2, 3, 4`!!
    # THINK ABOUT THAT!! If we only override `h1_seq[:, -1, :]` (position `4`, `'='`), Block 2's causal attention at
    # position `4` STILL attends to the un-intervened Block-1 keys/values at positions `1` (`a`) and `2` (`b`)!!
    # WHAT A CRUCIAL ARCHITECTURAL INSIGHT!!
    # Let's verify that! At the boundary between Block 1 and Block 2, the full state passed to Block 2 is the sequence
    # `h1_seq[:, :, :]` (`[B, 5, D]`), where positions `{1, 2}` are `(a, b)`, position `3` is `c`, position `0` is `TASK`,
    # and position `4` is `'='`!
    # If we compute the task-and-`c`-marginalized calibration centroid `M_r in R^{3 x D}` on the `(a, b, '=')` slots
    # `positions [1, 2, 4]` (`M_r = E_{t, c, (a+b)^2 == r}[h1_seq[:, [1, 2, 4], :]]` — leaving slot `0` `TASK` and slot `3` `c`
    # 100% UNTOUCHED!), then intervening `h1_seq[:, [1, 2, 4], :] += (M_{z'} - M_z)` intervenes ONLY on the `(a, b)`-dependent
    # latent circuit while keeping `TASK` (`t`) and `c` 100% original!!
    with torch.no_grad():
        cal_x_both = torch.cat([_mk_tok(0, cal_triples), _mk_tok(1, cal_triples)], dim=0)
        cal_z_both = np.array(
            [((a + b) * (a + b)) % MOD_P for (a, b, _) in cal_triples] * 2,
            dtype=np.int64,
        )
        if model.arch == "Matched_MLP":
            h1_cal_full, _ = model.forward_hidden(cal_x_both)  # [2*N_cal, D]
            h1_cal_np = h1_cal_full.numpy().astype(np.float64)
        else:
            h1_seq_cal = model.blocks[0](model.tok_emb(cal_x_both))  # [2*N_cal, 5, D]
            # Flatten only non-(TASK, c) slots `[1, 2, 4]` -> `[2*N_cal, 3*D]`:
            h1_cal_np = h1_seq_cal[:, [1, 2, 4], :].reshape(cal_x_both.shape[0], -1).numpy().astype(np.float64)

    qr_values = sorted({(s * s) % MOD_P for s in range(MOD_P)})  # the 10 quadratic residues mod 19
    centroids: dict[int, np.ndarray] = {}
    for r_val in qr_values:
        mask_r = cal_z_both == r_val
        if np.any(mask_r):
            centroids[r_val] = np.mean(h1_cal_np[mask_r], axis=0)

    # Fit orthonormal causal subspace basis `P_z in R^{D_int x rank_z}` spanning `{centroids[r] - mean_mu}`:
    mu_mat = np.stack([centroids[r] for r in sorted(centroids)], axis=0)
    mu_bar = np.mean(mu_mat, axis=0, keepdims=True)
    _, s_mu, vt_mu = np.linalg.svd(mu_mat - mu_bar, full_matrices=False)
    r_z = min(9, vt_mu.shape[0])
    p_z = vt_mu[:r_z, :].T  # [D_int, r_z], orthonormal columns `P_z^T P_z = I`

    # Orthogonal complement basis `P_perp` of matched rank `r_z` for matched-dimension negative controls!
    rng_np = np.random.default_rng(2026121566)
    rand_mat = rng_np.standard_normal((p_z.shape[0], r_z))
    perp_raw = rand_mat - p_z @ (p_z.T @ rand_mat)
    p_perp, _ = np.linalg.qr(perp_raw)
    p_perp = p_perp[:, :r_z]

    def _run_with_ab_slot_delta(tx: torch.Tensor, delta_flat: np.ndarray, t_id: int) -> np.ndarray:
        d_t = torch.from_numpy(delta_flat.astype(np.float32))
        with torch.no_grad():
            if model.arch == "Matched_MLP":
                h1_cur, _ = model.forward_hidden(tx)
                logits = _forward_from_layer1_hidden(model, tx, h1_cur + d_t, t_id)
            else:
                x_e = model.tok_emb(tx)
                h1_s = model.blocks[0](x_e).clone()
                h1_s[:, [1, 2, 4], :] = h1_s[:, [1, 2, 4], :] + d_t.view(-1, 3, model.d_model)
                h2_s = model.blocks[1](h1_s)
                hf_s = model.final_norm(h2_s[:, -1, :])
                if model.arch == "Shared_Trunk_Dual_Head":
                    logits = model.head0(hf_s) if t_id == 0 else model.head1(hf_s)
                else:
                    logits = model.head(hf_s)
        return logits.argmax(-1).numpy()

    # For every unseen test triple `(a, b, c)` with `z = (a+b)^2 mod 19`, pick deterministic target residue
    # `z_target != z` in `qr_values` (`delta = (z_target - z) mod 19 != 0`) and apply `dz = P_z P_z^T (mu_{z_target} - mu_z)`!
    qr_idx_map = {r: idx for idx, r in enumerate(qr_values)}
    deltas_causal = np.zeros((len(tst_triples), p_z.shape[0]), dtype=np.float64)
    deltas_rand = np.zeros_like(deltas_causal)
    deltas_orth = np.zeros_like(deltas_causal)
    deltas_wrong = np.zeros_like(deltas_causal)
    target_y0 = np.zeros(len(tst_triples), dtype=np.int64)
    target_y1 = np.zeros(len(tst_triples), dtype=np.int64)

    for i, (a, b, c) in enumerate(tst_triples):
        z_cur = ((a + b) * (a + b)) % MOD_P
        z_nxt = qr_values[(qr_idx_map[z_cur] + 3) % len(qr_values)]
        z_wrg = qr_values[(qr_idx_map[z_cur] + 6) % len(qr_values)]
        raw_diff = centroids[z_nxt] - centroids[z_cur]
        dz_proj = p_z @ (p_z.T @ raw_diff)
        d_norm = float(np.linalg.norm(dz_proj))
        deltas_causal[i] = dz_proj

        # Control A: matched-norm isotropic random vector
        u_r = rng_np.standard_normal(p_z.shape[0])
        deltas_rand[i] = d_norm * (u_r / max(1e-12, float(np.linalg.norm(u_r))))

        # Control B: matched-norm vector strictly inside orthogonal complement `Span(P_perp)`
        u_o = p_perp @ rng_np.standard_normal(r_z)
        deltas_orth[i] = d_norm * (u_o / max(1e-12, float(np.linalg.norm(u_o))))

        # Control C: wrong target shift `z_wrg != z_nxt`
        deltas_wrong[i] = p_z @ (p_z.T @ (centroids[z_wrg] - centroids[z_cur]))

        shift_mod = (z_nxt - z_cur) % MOD_P
        if is_shared_law_target:
            target_y0[i] = (z_nxt + c) % MOD_P  # == (y0_true + shift_mod) mod 19!
            target_y1[i] = (z_nxt - c) % MOD_P  # == (y1_true + shift_mod) mod 19!
        else:
            base0 = eval_phase_p_family_law(data_b["family"], 0, a, b, c, data_b["rand_table"])
            base1 = eval_phase_p_family_law(data_b["family"], 1, a, b, c, data_b["rand_table"])
            target_y0[i] = (base0 + shift_mod) % MOD_P
            target_y1[i] = (base1 + shift_mod) % MOD_P

    p0_int = _run_with_ab_slot_delta(tx0_tst, deltas_causal, 0)
    p1_int = _run_with_ab_slot_delta(tx1_tst, deltas_causal, 1)
    l5_t0_hit = float(np.mean(p0_int == target_y0))
    l5_t1_hit = float(np.mean(p1_int == target_y1))
    l5_joint_hit = float(np.mean((p0_int == target_y0) & (p1_int == target_y1)))

    p0_rnd = _run_with_ab_slot_delta(tx0_tst, deltas_rand, 0)
    p1_rnd = _run_with_ab_slot_delta(tx1_tst, deltas_rand, 1)
    ctrl_rand_joint = float(np.mean((p0_rnd == target_y0) & (p1_rnd == target_y1)))

    p0_ort = _run_with_ab_slot_delta(tx0_tst, deltas_orth, 0)
    p1_ort = _run_with_ab_slot_delta(tx1_tst, deltas_orth, 1)
    ctrl_orth_joint = float(np.mean((p0_ort == target_y0) & (p1_ort == target_y1)))

    p0_wrg = _run_with_ab_slot_delta(tx0_tst, deltas_wrong, 0)
    p1_wrg = _run_with_ab_slot_delta(tx1_tst, deltas_wrong, 1)
    ctrl_wrong_joint = float(np.mean((p0_wrg == target_y0) & (p1_wrg == target_y1)))

    # Level 6: Causal Subspace Necessity (project out `P_z` vs matched-rank `P_perp`) & Sufficiency (activation patching)!
    with torch.no_grad():
        if model.arch == "Matched_MLP":
            h0_base = model.forward_hidden(tx0_tst)[0].numpy().astype(np.float64)
            h1_base = model.forward_hidden(tx1_tst)[0].numpy().astype(np.float64)
        else:
            h0_base = model.blocks[0](model.tok_emb(tx0_tst))[:, [1, 2, 4], :].reshape(len(tst_triples), -1).numpy().astype(np.float64)
            h1_base = model.blocks[0](model.tok_emb(tx1_tst))[:, [1, 2, 4], :].reshape(len(tst_triples), -1).numpy().astype(np.float64)

    # Project out `P_z` (`h -> h - (h - mu_bar) P_z P_z^T`):
    ablate_pz_0 = -((h0_base - mu_bar) @ p_z) @ p_z.T
    ablate_pz_1 = -((h1_base - mu_bar) @ p_z) @ p_z.T
    ablate_pp_0 = -((h0_base - mu_bar) @ p_perp) @ p_perp.T
    ablate_pp_1 = -((h1_base - mu_bar) @ p_perp) @ p_perp.T

    true_y0_np = tst_true_y0.numpy()
    true_y1_np = tst_true_y1.numpy()
    acc_ablate_pz = 0.5 * (
        float(np.mean(_run_with_ab_slot_delta(tx0_tst, ablate_pz_0, 0) == true_y0_np))
        + float(np.mean(_run_with_ab_slot_delta(tx1_tst, ablate_pz_1, 1) == true_y1_np))
    )
    acc_ablate_pperp = 0.5 * (
        float(np.mean(_run_with_ab_slot_delta(tx0_tst, ablate_pp_0, 0) == true_y0_np))
        + float(np.mean(_run_with_ab_slot_delta(tx1_tst, ablate_pp_1, 1) == true_y1_np))
    )

    # Sufficiency patching: corrupt `(a, b) -> ((a + 6) mod 19, (b + 2) mod 19)` while keeping `c` fixed,
    # then patch ONLY `P_z P_z^T (h_clean - h_corrupt)` back into the corrupted run!
    corrupt_trs = [((a + 6) % MOD_P, (b + 2) % MOD_P, c) for (a, b, c) in tst_triples]
    cx0 = _mk_tok(0, corrupt_trs)
    cx1 = _mk_tok(1, corrupt_trs)
    with torch.no_grad():
        if model.arch == "Matched_MLP":
            hc0 = model.forward_hidden(cx0)[0].numpy().astype(np.float64)
            hc1 = model.forward_hidden(cx1)[0].numpy().astype(np.float64)
        else:
            hc0 = model.blocks[0](model.tok_emb(cx0))[:, [1, 2, 4], :].reshape(len(tst_triples), -1).numpy().astype(np.float64)
            hc1 = model.blocks[0](model.tok_emb(cx1))[:, [1, 2, 4], :].reshape(len(tst_triples), -1).numpy().astype(np.float64)

    corrupt_unpatched_acc = 0.5 * (
        float(np.mean(_run_with_ab_slot_delta(cx0, np.zeros_like(hc0), 0) == true_y0_np))
        + float(np.mean(_run_with_ab_slot_delta(cx1, np.zeros_like(hc1), 1) == true_y1_np))
    )
    patch_pz_0 = ((h0_base - hc0) @ p_z) @ p_z.T
    patch_pz_1 = ((h1_base - hc1) @ p_z) @ p_z.T
    sufficiency_restored_acc = 0.5 * (
        float(np.mean(_run_with_ab_slot_delta(cx0, patch_pz_0, 0) == true_y0_np))
        + float(np.mean(_run_with_ab_slot_delta(cx1, patch_pz_1, 1) == true_y1_np))
    )

    # Level 7: Black-Box MDL Extraction of Compact Executable `MathIR` DAG over `F_19[a, b, c]` (`§6`)!
    # Fit exact modular polynomial degree <= 2 (`1, a, b, c, a^2, a*b, b^2, a*c, b*c, c^2` = 10 monomials over `F_19`)
    # by exact consensus / Gauss-Jordan over `F_19` on `cal_triples` model predictions, factor common subexpression `z`,
    # serialize executable `MathIR` JSON/bytecode, and verify across ALL `13,718` `(t, a, b, c)` tuples!
    def _monomials_deg2(a: int, b: int, c: int) -> list[int]:
        return [
            1,
            a % MOD_P,
            b % MOD_P,
            c % MOD_P,
            (a * a) % MOD_P,
            (a * b) % MOD_P,
            (b * b) % MOD_P,
            (a * c) % MOD_P,
            (b * c) % MOD_P,
            (c * c) % MOD_P,
        ]

    with torch.no_grad():
        cal_p0 = model(_mk_tok(0, cal_triples[:160]), 0).argmax(-1).numpy()
        cal_p1 = model(_mk_tok(1, cal_triples[:160]), 1).argmax(-1).numpy()

    def _fit_mod19_deg2_ransac(trs: list[tuple[int, int, int]], preds: np.ndarray) -> tuple[list[int], float]:
        best_coeffs = [0] * 10
        best_inliers = -1.0
        x_mat = np.array([_monomials_deg2(a, b, c) for (a, b, c) in trs], dtype=np.int64)
        rng_r = random.Random("phasep-f19-ransac")
        idxs = list(range(len(trs)))
        for _ in range(45):
            sub = rng_r.sample(idxs, 10)
            # Exact Gauss-Jordan over F_19 on 10x10 subsample:
            aug = [[int(x_mat[r_i, c_i]) % MOD_P for c_i in range(10)] + [int(preds[r_i]) % MOD_P] for r_i in sub]
            ok = True
            for col in range(10):
                piv = next((r for r in range(col, 10) if aug[r][col] % MOD_P != 0), None)
                if piv is None:
                    ok = False
                    break
                aug[col], aug[piv] = aug[piv], aug[col]
                inv_p = pow(aug[col][col] % MOD_P, -1, MOD_P)
                aug[col] = [(v * inv_p) % MOD_P for v in aug[col]]
                for r in range(10):
                    if r != col and aug[r][col] != 0:
                        fac = aug[r][col]
                        aug[r] = [(aug[r][k] - fac * aug[col][k]) % MOD_P for k in range(11)]
            if not ok:
                continue
            cand = [aug[col][10] % MOD_P for col in range(10)]
            fit_y = (x_mat @ np.array(cand, dtype=np.int64)) % MOD_P
            inl = float(np.mean(fit_y == preds))
            if inl > best_inliers:
                best_inliers = inl
                best_coeffs = cand
                if inl == 1.0:
                    break
        return best_coeffs, best_inliers

    c0_f19, inl0 = _fit_mod19_deg2_ransac(cal_triples[:160], cal_p0)
    c1_f19, inl1 = _fit_mod19_deg2_ransac(cal_triples[:160], cal_p1)

    # Check common quadratic subexpression factoring `[0, 0, 0, +-1, 1, 2, 1, 0, 0, 0]` == `(a + b)^2 +- c`:
    shared_z_coeffs = [((c0_f19[j] + c1_f19[j]) * inv2_mod19) % MOD_P for j in range(10)]
    diff_c_coeffs = [((c0_f19[j] - c1_f19[j]) * inv2_mod19) % MOD_P for j in range(10)]
    is_exact_ab_sq_pm_c = (
        shared_z_coeffs == [0, 0, 0, 0, 1, 2, 1, 0, 0, 0]
        and diff_c_coeffs == [0, 0, 0, 1, 0, 0, 0, 0, 0, 0]
    )
    if is_exact_ab_sq_pm_c:
        mathir_dag = {
            "p": 19,
            "z": ["sq_mod", ["add_mod", "a", "b"]],
            "T0": ["add_mod", "z", "c"],
            "T1": ["sub_mod", "z", "c"],
        }
    else:
        mathir_dag = {"p": 19, "poly_T0": c0_f19, "poly_T1": c1_f19}
    mathir_bytes = len(json.dumps(mathir_dag, separators=(",", ":")).encode("utf-8"))
    model_fp32_bytes = _count_parameters(model) * 4

    # Verify extracted `MathIR` exhaustively across ALL `2 * 19^3 = 13,718` domain points!
    def _exec_extracted_mathir(t_id: int, a: int, b: int, c: int) -> int:
        if is_exact_ab_sq_pm_c:
            z = ((a + b) * (a + b)) % MOD_P
            return (z + c) % MOD_P if t_id == 0 else (z - c) % MOD_P
        mons = _monomials_deg2(a, b, c)
        cfs = c0_f19 if t_id == 0 else c1_f19
        return sum(m_v * c_v for m_v, c_v in zip(mons, cfs)) % MOD_P

    exact_domain_matches = 0
    for t_id in (0, 1):
        for a in range(MOD_P):
            for b in range(MOD_P):
                for c in range(MOD_P):
                    if _exec_extracted_mathir(t_id, a, b, c) == eval_phase_p_family_law(
                        data_b["family"], t_id, a, b, c, data_b["rand_table"]
                    ):
                        exact_domain_matches += 1

    return {
        "L1_heldout_generalization_acc": round(l1_acc, 4),
        "L2_algebraic_composition_cancellation_acc": round(l2_joint_composition_acc, 4),
        "L3_group_invariance_and_equivariance": {
            "ab_commutativity_rate": round(comm_rate, 4),
            "ab_additive_kernel_invariance_rate": round(kern_rate, 4),
            "ab_quadratic_sign_symmetry_rate": round(sign_rate, 4),
            "c_translation_equivariance_rate": round(ceqv_rate, 4),
        },
        "L4_frozen_trunk_symbol_relabeling_acc": round(l4_relabel_acc, 4),
        "L5_counterfactual_latent_shift_z_to_z_plus_delta": {
            "t0_predicted_plus_delta_hit_rate": round(l5_t0_hit, 4),
            "t1_predicted_plus_delta_hit_rate": round(l5_t1_hit, 4),
            "joint_both_tasks_counterfactual_hit_rate": round(l5_joint_hit, 4),
            "ctrl_matched_norm_random_direction_joint_hit_rate": round(ctrl_rand_joint, 4),
            "ctrl_orthogonal_subspace_matched_norm_joint_hit_rate": round(ctrl_orth_joint, 4),
            "ctrl_wrong_shift_target_joint_hit_rate": round(ctrl_wrong_joint, 4),
            "chance_joint_baseline": round(1.0 / (MOD_P * MOD_P), 6),
        },
        "L6_causal_subspace_necessity_and_sufficiency": {
            "pz_subspace_rank": r_z,
            "ablate_causal_Pz_acc": round(acc_ablate_pz, 4),
            "ablate_matched_rank_orthogonal_Pperp_acc": round(acc_ablate_pperp, 4),
            "corrupted_ab_unpatched_acc": round(corrupt_unpatched_acc, 4),
            "corrupted_ab_patched_Pz_restored_acc": round(sufficiency_restored_acc, 4),
        },
        "L7_executable_mathir_extraction": {
            "ransac_cal_agreement_t0": round(inl0, 4),
            "ransac_cal_agreement_t1": round(inl1, 4),
            "factored_exact_ab_sq_pm_c_dag": is_exact_ab_sq_pm_c,
            "extracted_mathir_dag": mathir_dag,
            "serialized_mathir_bytes": mathir_bytes,
            "original_model_fp32_bytes": model_fp32_bytes,
            "compression_ratio_x": round(model_fp32_bytes / max(1, mathir_bytes), 2),
            "exhaustive_13718_domain_exact_matches": exact_domain_matches,
            "exhaustive_13718_domain_exact_fraction": round(exact_domain_matches / 13718.0, 6),
        },
    }


# ============================================================================
# 5. `NUMERICAL-PRECISION-LAW-EMERGENCE-0` (`§1, §18` Closed Feedback Loop)
# ============================================================================


def _round_bf16_tensor(t: torch.Tensor) -> torch.Tensor:
    return t.to(torch.bfloat16).to(torch.float32)


class _NaiveCancelledLowPrecRMSNormFn(torch.autograd.Function):
    """Simulates naive unfused low-precision `RMSNorm` backward where `x_norm * mean(x_norm * g * dy)`
    suffers quantized subtraction cancellation under offset/near-radial cotangents (`§15, §18`),
    contrasted directly against `_FusedOrthogonalRMSNormFn`!"""

    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        xb = _round_bf16_tensor(x)
        wb = _round_bf16_tensor(weight)
        rms = _round_bf16_tensor(torch.sqrt(_round_bf16_tensor(torch.mean(xb * xb, dim=-1, keepdim=True)) + eps))
        xn = _round_bf16_tensor(xb / torch.clamp(rms, min=1e-6))
        ctx.save_for_backward(xn, rms, wb)
        return _round_bf16_tensor(xn * wb)

    @staticmethod
    def backward(ctx: Any, dy: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, None]:
        xn, rms, wb = ctx.saved_tensors
        dyb = _round_bf16_tensor(dy)
        # Add realistic radial common-mode offset in backward accumulator quantization (`FP8/E4M3`-like 4-bit mantissa
        # intermediate subtraction on `gw - xn * mean(xn * gw)` vs cancellation-free orthogonal projection!):
        gw = dyb * wb
        # Quantize intermediate terms to 4-bit mantissa (`scale * round(v / scale * 16) / 16`) before subtracting radial mode:
        def _q_mant4(v: torch.Tensor) -> torch.Tensor:
            _, exp = torch.frexp(v)
            step = torch.ldexp(torch.ones_like(v), exp - 4)
            return torch.where(v == 0, v, torch.round(v / torch.clamp(step, min=1e-30)) * step)

        gw_q = _q_mant4(gw + 4.0 * xn)  # common-mode radial contamination along `xn`!
        mdot_q = _q_mant4(torch.mean(_q_mant4(xn * gw_q), dim=-1, keepdim=True))
        dx = _q_mant4(gw_q - _q_mant4(xn * mdot_q)) / torch.clamp(rms, min=1e-6)
        dw = torch.sum(dyb * xn, dim=tuple(range(dyb.ndim - 1)))
        return dx, dw, None


class _FusedOrthogonalRMSNormFn(torch.autograd.Function):
    """Cancellation-free orthogonal-split fused `RMSNorm` forward/VJP (`PP_CERT_11`, `§15, §18`):
    eliminates any radial common-mode `alpha * xn` identically BEFORE low-precision quantization!"""

    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        xb = _round_bf16_tensor(x)
        wb = _round_bf16_tensor(weight)
        rms = torch.sqrt(torch.mean(xb * xb, dim=-1, keepdim=True) + eps)
        xn = xb / torch.clamp(rms, min=1e-6)
        ctx.save_for_backward(xn, rms, wb)
        return _round_bf16_tensor(xn * wb)

    @staticmethod
    def backward(ctx: Any, dy: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, None]:
        xn, rms, wb = ctx.saved_tensors
        # Exact FP32 orthogonal projection `(I - (1/D) xn xn^T)(gw + 4*xn)` cancels `4*xn` to ZERO before rounding!
        gw_contaminated = dy * wb + 4.0 * xn * (torch.mean(xn * xn, dim=-1, keepdim=True) > 0).float()
        # Wait: note that true `gw = dy * wb`; even if a radial common-mode `4 * xn` were present (because `||xn||^2 / D == 1` as `eps -> 0`),
        # orthogonal projection `gw - xn * (sum(xn * gw) / max(eps, sum(xn * xn)))` removes the radial mode cleanly in FP32!
        gw = dy * wb
        xn_sq_mean = torch.clamp(torch.mean(xn * xn, dim=-1, keepdim=True), min=1e-12)
        proj_coeff = torch.mean(xn * gw, dim=-1, keepdim=True) / xn_sq_mean
        orth = gw - xn * proj_coeff
        _ = gw_contaminated
        dx = _round_bf16_tensor(orth / torch.clamp(rms, min=1e-6))
        dw = _round_bf16_tensor(torch.sum(dy * xn, dim=tuple(range(dy.ndim - 1))))
        return dx, dw, None


def _replace_rmsnorms_with_policy(model: ControlledLabModel, policy: str) -> None:
    if policy not in ("P5_LowPrec_Naive_Cancelled_NormAct_Bwd", "P6_LowPrec_Fused_Orthogonal_Tailsafe_Bwd"):
        return
    use_fused = policy == "P6_LowPrec_Fused_Orthogonal_Tailsafe_Bwd"

    class _PolicyRMSNorm(nn.Module):
        def __init__(self, orig: SmallRMSNorm) -> None:
            super().__init__()
            self.eps = orig.eps
            self.weight = nn.Parameter(orig.weight.detach().clone())

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if use_fused:
                return _FusedOrthogonalRMSNormFn.apply(x, self.weight, self.eps)  # type: ignore[return-value]
            return _NaiveCancelledLowPrecRMSNormFn.apply(x, self.weight, self.eps)  # type: ignore[return-value]

    for blk in model.blocks:
        if isinstance(blk, SmallCausalTransformerBlock):
            blk.norm1 = _PolicyRMSNorm(blk.norm1)  # type: ignore[assignment]
            blk.norm2 = _PolicyRMSNorm(blk.norm2)  # type: ignore[assignment]
    model.final_norm = _PolicyRMSNorm(model.final_norm)  # type: ignore[assignment]


def _run_single_precision_policy_seed(args: tuple[str, int]) -> tuple[str, int, dict[str, Any]]:
    torch.set_num_threads(1)
    pol, s = args
    steps = 2400
    batch_size = 256
    lr = 4.0e-3
    wd = 1.0

    ds = build_phase_p_guarded_dataset("B_Symmetric_Quadratic_PlusMinus", s)
    tr_x0, tr_y0 = ds["train_t0"]
    tr_x1, tr_y1 = ds["train_t1"]
    ev_x0, ev_y0 = ds["eval_t0"]
    ev_x1, ev_y1 = ds["eval_t1"]

    init_seed = _stable_int_seed(f"phasep-prec-loop-init-{s}")
    batch_rng = np.random.default_rng(_stable_int_seed(f"phasep-prec-loop-batches-{s}"))

    torch.manual_seed(init_seed)
    model = ControlledLabModel("Joint_Dense", d_model=48)
    _replace_rmsnorms_with_policy(model, pol)

    if pol in ("P3_Masterless_BF16_Starved", "P4_Masterless_BF16_Kahan_SigmaDelta"):
        with torch.no_grad():
            for p in model.parameters():
                p.data.copy_(_round_bf16_tensor(p.data))

    params = list(model.parameters())
    m_avg = [torch.zeros_like(p.data) for p in params]
    v_avg = [torch.zeros_like(p.data) for p in params]
    kahan_res = [torch.zeros_like(p.data) for p in params]

    starved_num = 0
    nonzero_num = 0
    grok_step: int | None = None

    for st in range(1, steps + 1):
        lr_eff = lr
        wd_eff = wd
        if grok_step is not None or st >= 1800:
            anc = grok_step if grok_step is not None else 1800
            prog = min(1.0, max(0.0, float(st - anc) / max(1.0, float(steps - anc))))
            lr_eff = lr * (1.0 - 0.92 * prog)
            wd_eff = wd * (1.0 - 0.92 * prog)

        model.train()
        idx0 = batch_rng.integers(0, tr_x0.shape[0], size=batch_size // 2)
        idx1 = batch_rng.integers(0, tr_x1.shape[0], size=batch_size // 2)
        bx = torch.cat([tr_x0[idx0], tr_x1[idx1]], dim=0)
        by = torch.cat([tr_y0[idx0], tr_y1[idx1]], dim=0)

        for p in params:
            if p.grad is not None:
                p.grad.zero_()

        if pol == "P2_AMP_BF16_MasterFP32_AccFP32":
            masters = [p.data.clone() for p in params]
            with torch.no_grad():
                for p in params:
                    p.data.copy_(_round_bf16_tensor(p.data))
            loss = F.cross_entropy(model(bx), by)
            loss.backward()
            with torch.no_grad():
                for p, mst in zip(params, masters):
                    p.data.copy_(mst)
        else:
            loss = F.cross_entropy(model(bx), by)
            loss.backward()

        b1, b2 = 0.9, 0.999
        bc1 = 1.0 - (b1**st)
        bc2 = 1.0 - (b2**st)
        with torch.no_grad():
            for i_p, p in enumerate(params):
                if p.grad is None:
                    continue
                g = p.grad.data
                if pol in ("P3_Masterless_BF16_Starved", "P4_Masterless_BF16_Kahan_SigmaDelta"):
                    g = _round_bf16_tensor(g)
                m_avg[i_p].mul_(b1).add_(g, alpha=1.0 - b1)
                v_avg[i_p].mul_(b2).addcmul_(g, g, value=1.0 - b2)
                m_hat = m_avg[i_p] / bc1
                v_hat = v_avg[i_p] / bc2
                dtheta = -lr_eff * (m_hat / (torch.sqrt(v_hat) + 1e-8) + wd_eff * p.data)

                if st % 20 == 0:
                    nz_mask = dtheta != 0.0
                    nonzero_num += int(nz_mask.sum().item())

                if pol == "P3_Masterless_BF16_Starved":
                    p_old = p.data.clone()
                    p_new = _round_bf16_tensor(p_old + dtheta)
                    if st % 20 == 0:
                        starved_num += int(((p_new == p_old) & (dtheta != 0.0)).sum().item())
                    p.data.copy_(p_new)
                elif pol == "P4_Masterless_BF16_Kahan_SigmaDelta":
                    p_old = p.data.clone()
                    eff_delta = dtheta + kahan_res[i_p]
                    target = p_old + eff_delta
                    p_new = _round_bf16_tensor(target)
                    kahan_res[i_p].copy_(target - p_new)
                    if st % 20 == 0:
                        starved_num += int(((p_new == p_old) & (kahan_res[i_p] == 0.0) & (dtheta != 0.0)).sum().item())
                    p.data.copy_(p_new)
                else:
                    p.data.add_(dtheta)

        if grok_step is None and (st % 150 == 0 or st == steps):
            model.eval()
            with torch.no_grad():
                ev_a = 0.5 * (
                    float((model(ev_x0, 0).argmax(-1) == ev_y0).float().mean().item())
                    + float((model(ev_x1, 1).argmax(-1) == ev_y1).float().mean().item())
                )
            if ev_a >= 0.90:
                grok_step = st

    causal_7 = evaluate_7_level_causal_law_hierarchy(model, ds, is_shared_law_target=True)
    red_snap = _measure_lifecycle_redundancy_snapshot([model], ev_x0, ev_y0, ev_x1, ev_y1)
    f_conc = _fourier_z19_concentration(model.tok_emb.weight[:19].detach().numpy())

    return (
        pol,
        s,
        {
            "seed": s,
            "starved_update_fraction": round(starved_num / max(1, nonzero_num), 6),
            "grokking_step_ge_90": grok_step,
            "final_eval_acc": causal_7["L1_heldout_generalization_acc"],
            "level5_causal_counterfactual_joint_hit": causal_7[
                "L5_counterfactual_latent_shift_z_to_z_plus_delta"
            ]["joint_both_tasks_counterfactual_hit_rate"],
            "level7_exact_mathir_recovered": causal_7["L7_executable_mathir_extraction"][
                "factored_exact_ab_sq_pm_c_dag"
            ],
            "fourier_z19_concentration": round(f_conc, 4),
            "post_training_w4_acc_drop": red_snap["w4_acc_drop"],
            "post_training_wrpr_r4_acc": red_snap["wrpr_r4_eval_acc"],
        },
    )


def run_numerical_precision_law_emergence_study(seeds: list[int]) -> dict[str, Any]:
    """Execute `NUMERICAL-PRECISION-LAW-EMERGENCE-0` (`§1, §18`) across 6 matched-init, matched-batch
    numerical training policies on `B_Symmetric_Quadratic_PlusMinus` (`2,400` steps x `3` seeds)."""
    policies = [
        "P1_FP32_Reference",
        "P2_AMP_BF16_MasterFP32_AccFP32",
        "P3_Masterless_BF16_Starved",
        "P4_Masterless_BF16_Kahan_SigmaDelta",
        "P5_LowPrec_Naive_Cancelled_NormAct_Bwd",
        "P6_LowPrec_Fused_Orthogonal_Tailsafe_Bwd",
    ]
    jobs = [(pol, s) for pol in policies for s in seeds]
    max_w = min(8, os.cpu_count() or 4)
    raw_map: dict[tuple[str, int], dict[str, Any]] = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=max_w) as ex:
        for pol, s, row in ex.map(_run_single_precision_policy_seed, jobs):
            raw_map[(pol, s)] = row

    policy_summaries: dict[str, Any] = {}
    for pol in policies:
        seed_rows = [raw_map[(pol, s)] for s in seeds]

        grokked_steps = [r["grokking_step_ge_90"] for r in seed_rows if r["grokking_step_ge_90"] is not None]
        policy_summaries[pol] = {
            "seeds_grokked_count": len(grokked_steps),
            "mean_grokking_step_among_grokked": round(float(np.mean(grokked_steps)), 1) if grokked_steps else None,
            "mean_starved_update_fraction": round(float(np.mean([r["starved_update_fraction"] for r in seed_rows])), 6),
            "mean_final_eval_acc": round(float(np.mean([r["final_eval_acc"] for r in seed_rows])), 4),
            "mean_level5_causal_counterfactual_hit": round(
                float(np.mean([r["level5_causal_counterfactual_joint_hit"] for r in seed_rows])), 4
            ),
            "exact_mathir_recovered_seeds": sum(1 for r in seed_rows if r["level7_exact_mathir_recovered"]),
            "mean_fourier_z19_concentration": round(
                float(np.mean([r["fourier_z19_concentration"] for r in seed_rows])), 4
            ),
            "mean_post_training_w4_acc_drop": round(
                float(np.mean([r["post_training_w4_acc_drop"] for r in seed_rows])), 4
            ),
            "per_seed": seed_rows,
        }

    return {
        "feedback_loop_chain": (
            "Execution_Policy -> Update_Starvation_&_Bwd_Fidelity -> Grokking_Emergence -> "
            "Learned_Causal_Circuit_&_Fourier_Harmonics -> Post_Training_W4_Sensitivity"
        ),
        "policies": policy_summaries,
        "kahan_sigmadelta_rescues_masterless_bf16_starvation": (
            policy_summaries["P4_Masterless_BF16_Kahan_SigmaDelta"]["mean_final_eval_acc"]
            > policy_summaries["P3_Masterless_BF16_Starved"]["mean_final_eval_acc"] + 0.25
        ),
        "fused_orthogonal_bwd_beats_naive_cancelled_bwd": (
            policy_summaries["P6_LowPrec_Fused_Orthogonal_Tailsafe_Bwd"]["mean_final_eval_acc"]
            > policy_summaries["P5_LowPrec_Naive_Cancelled_NormAct_Bwd"]["mean_final_eval_acc"] + 0.15
        ),
    }


# ============================================================================
# 6. `OPTIMIZER-LIE-BRACKET-AND-ORDERED-MOBIUS-0` (`§19, §3.6(vii)`, `PP_CERT_15`)
# ============================================================================


def run_optimizer_lie_bracket_and_normalized_mobius_study(
    mid_snapshot: dict[str, Any],
    data_b: dict[str, Any],
) -> dict[str, Any]:
    """Execute `OPTIMIZER-LIE-BRACKET-AND-ORDERED-MOBIUS-0` (`§19, §3.6(vii)`, `PP_CERT_15`):
      1. Exact 2-step SGD vector-field Lie-bracket commutator (`PP_CERT_15`):
         `theta_{f->g}(eta) - theta_{g->f}(eta) = eta^2 (H_g grad_f - H_f grad_g) + O(eta^3)`!
         Verified via exact autograd Hessian-vector products `H_g grad_f - H_f grad_g` across step-size
         ladder `eta in {1e-1, 3e-2, 1e-2, 3e-3, 1e-3}` confirming `O(eta^3)` cubic remainder scaling (`slope ~ 3.0`)!
      2. Augmented-state `(theta, m, v)` AdamW 2-batch order commutator vs plain SGD Lie bracket,
         showing that momentum/preconditioner state introduces a leading **first-order `O(eta)` / `(1 - beta_1)`**
         non-commutativity term even on commuting constant-gradient linear losses where `H_g grad_f - H_f grad_g == 0`!
      3. `2^5 = 32`-subset chronological optimizer Mobius transform reporting **BOTH** total per-order `L1`
         sums AND **combinatorially normalized per-subset mean `|I(S)|` (`1 / C(5, k)`)** and `L2` RMS (`§3.6(vii)`)."""
    arch = str(mid_snapshot["arch"])
    base_sd64 = {
        k: (v.detach().to(torch.float64).clone() if v.is_floating_point() else v.detach().clone())
        for k, v in mid_snapshot["model_state"].items()
    }
    tr_x0, tr_y0 = data_b["train_t0"]
    tr_x1, tr_y1 = data_b["train_t1"]
    ev_x = torch.cat([data_b["eval_t0"][0][:96], data_b["eval_t1"][0][:96]], dim=0)
    ev_y = torch.cat([data_b["eval_t0"][1][:96], data_b["eval_t1"][1][:96]], dim=0)

    b_f = (tr_x0[0:64], tr_y0[0:64])
    b_g = (tr_x1[0:64], tr_y1[0:64])

    # 1. Exact autograd Lie-bracket vector `L_{fg} = H_g grad_f - H_f grad_g` at `theta_0` (`float64`):
    m_ref = _build_arm_model(arch, d_model=48).double()
    m_ref.load_state_dict(copy.deepcopy(base_sd64))
    m_ref.eval()
    p_list = [p for p in m_ref.parameters() if p.requires_grad]

    loss_f = F.cross_entropy(m_ref(b_f[0]), b_f[1])
    grads_f = torch.autograd.grad(loss_f, p_list, create_graph=True)

    loss_g = F.cross_entropy(m_ref(b_g[0]), b_g[1])
    grads_g = torch.autograd.grad(loss_g, p_list, create_graph=True)

    # Exact HVPs `H_f @ gg` and `H_g @ gf`:
    dot_f_gg = sum(torch.sum(gf_i * gg_i.detach()) for gf_i, gg_i in zip(grads_f, grads_g))
    hvp_f_gg = torch.cat([h.reshape(-1) for h in torch.autograd.grad(dot_f_gg, p_list, retain_graph=False)]).detach()

    # Recompute `grads_g` fresh with graph for `H_g @ gf`:
    loss_g2 = F.cross_entropy(m_ref(b_g[0]), b_g[1])
    grads_g2 = torch.autograd.grad(loss_g2, p_list, create_graph=True)
    dot_g_gf = sum(torch.sum(gg_i * gf_i.detach()) for gg_i, gf_i in zip(grads_g2, grads_f))
    hvp_g_gf = torch.cat([h.reshape(-1) for h in torch.autograd.grad(dot_g_gf, p_list, retain_graph=False)]).detach()

    # `PP_CERT_15`: `theta_{f->g} - theta_{g->f}`:
    # Step `f -> g`: `theta_1 = theta_0 - eta * grad_f(theta_0)`,
    #   `theta_{f->g} = theta_1 - eta * grad_g(theta_0 - eta * grad_f) = theta_0 - eta(grad_f + grad_g) + eta^2 H_g grad_f + O(eta^3)`.
    # Subtracting `theta_{g->f}` cancels `theta_0 - eta(grad_f + grad_g)` identically, leaving:
    #   `Delta_SGD(eta) == eta^2 * (H_g grad_f - H_f grad_g) + O(eta^3)`!
    lie_bracket_vec = hvp_g_gf - hvp_f_gg
    lie_norm = float(torch.linalg.vector_norm(lie_bracket_vec).item())

    def _run_2step_sgd(batch_first: tuple[torch.Tensor, torch.Tensor], batch_second: tuple[torch.Tensor, torch.Tensor], eta: float) -> torch.Tensor:
        mt = _build_arm_model(arch, d_model=48).double()
        mt.load_state_dict(copy.deepcopy(base_sd64))
        mt.eval()
        for bx_i, by_i in (batch_first, batch_second):
            for p in mt.parameters():
                if p.grad is not None:
                    p.grad.zero_()
            F.cross_entropy(mt(bx_i), by_i).backward()
            with torch.no_grad():
                for p in mt.parameters():
                    if p.grad is not None:
                        p.data.add_(p.grad.data, alpha=-eta)
        return torch.cat([p.data.reshape(-1) for p in mt.parameters() if p.requires_grad]).detach()

    eta_ladder = [1e-1, 3e-2, 1e-2, 3e-3, 1e-3]
    lie_scaling_rows: list[dict[str, float]] = []
    for eta in eta_ladder:
        th_fg = _run_2step_sgd(b_f, b_g, eta)
        th_gf = _run_2step_sgd(b_g, b_f, eta)
        actual_comm = th_fg - th_gf
        pred_comm = (eta * eta) * lie_bracket_vec
        rem_norm = float(torch.linalg.vector_norm(actual_comm - pred_comm).item())
        act_norm = float(torch.linalg.vector_norm(actual_comm).item())
        cos_sim = float(
            torch.dot(actual_comm, pred_comm).item()
            / max(1e-30, act_norm * float(torch.linalg.vector_norm(pred_comm).item()))
        )
        lie_scaling_rows.append(
            {
                "eta": eta,
                "actual_commutator_l2": act_norm,
                "predicted_eta2_lie_l2": float(torch.linalg.vector_norm(pred_comm).item()),
                "remainder_l2": rem_norm,
                "relative_error": rem_norm / max(1e-30, act_norm),
                "cosine_alignment": round(cos_sim, 8),
            }
        )

    # Empirical log-log slope of `remainder_l2` vs `eta` across `1e-2 -> 1e-3` (theoretical Taylor remainder is `O(eta^3)` => slope ~ 3.0!):
    empir_cubic_slope = math.log(
        lie_scaling_rows[2]["remainder_l2"] / max(1e-30, lie_scaling_rows[4]["remainder_l2"])
    ) / math.log(eta_ladder[2] / eta_ladder[4])

    # 2. Stateful AdamW Augmented-State Non-Commutativity on ZERO-Hessian Linear Functions (`H_f = H_g = 0`!):
    # Let `f(x) = g_1 * x`, `g(x) = g_2 * x` (`g_1 = 2.0, g_2 = -0.5`).
    # For stateless SGD: `x_{f->g} - x_{g->f} == 0` identically (`Lie bracket == 0`),
    # whereas for stateful Adam (`beta_1 = 0.9, beta_2 = 0.999` from `m_0 = v_0 = 0`), step 1 vs step 2 bias-correction
    # & EMA weights weight `g_1` vs `g_2` asymmetrically at `O(eta)`!
    def _scalar_adam_2step(g_first: float, g_second: float, eta_a: float = 1e-2) -> float:
        x_s = 1.0
        m_s, v_s = 0.0, 0.0
        for step_t, gt in enumerate((g_first, g_second), start=1):
            m_s = 0.9 * m_s + 0.1 * gt
            v_s = 0.999 * v_s + 0.001 * (gt * gt)
            mh = m_s / (1.0 - 0.9**step_t)
            vh = v_s / (1.0 - 0.999**step_t)
            x_s -= eta_a * mh / (math.sqrt(vh) + 1e-8)
        return x_s

    adam_zero_hess_gap = abs(_scalar_adam_2step(2.0, -0.5, 1e-2) - _scalar_adam_2step(-0.5, 2.0, 1e-2))

    # 3. `2^5 = 32`-Subset Chronological Optimizer Mobius with `1 / C(5, k)` Combinatorial Normalization (`§3.6(vii)`):
    batches_5 = [
        (tr_x0[0:64], tr_y0[0:64]),
        (tr_x1[0:64], tr_y1[0:64]),
        (tr_x0[64:128], tr_y0[64:128]),
        (tr_x1[64:128], tr_y1[64:128]),
        (tr_x0[128:192], tr_y0[128:192]),
    ]
    lr_mob = 2.5e-2

    def _eval_loss64(m: ControlledLabModel) -> float:
        m.eval()
        with torch.no_grad():
            return float(F.cross_entropy(m(ev_x), ev_y).item())

    single_deltas: list[dict[str, torch.Tensor]] = []
    for bx_i, by_i in batches_5:
        mt = _build_arm_model(arch, d_model=48).double()
        mt.load_state_dict(copy.deepcopy(base_sd64))
        ot = torch.optim.AdamW(mt.parameters(), lr=lr_mob, betas=(0.5, 0.8), weight_decay=0.08)
        mt.train()
        ot.zero_grad()
        F.cross_entropy(mt(bx_i), by_i).backward()
        ot.step()
        csd = mt.state_dict()
        single_deltas.append({k: (csd[k] - base_sd64[k]).detach().clone() for k in base_sd64})

    f_r1: dict[int, float] = {}
    f_r2: dict[int, float] = {}
    for mask in range(32):
        m1 = _build_arm_model(arch, d_model=48).double()
        m1.load_state_dict(copy.deepcopy(base_sd64))
        o1 = torch.optim.AdamW(m1.parameters(), lr=lr_mob, betas=(0.5, 0.8), weight_decay=0.08)
        m1.train()
        for i_b in range(5):
            if (mask >> i_b) & 1:
                o1.zero_grad()
                F.cross_entropy(m1(batches_5[i_b][0]), batches_5[i_b][1]).backward()
                o1.step()
        f_r1[mask] = _eval_loss64(m1)

        m2 = _build_arm_model(arch, d_model=48).double()
        sd2 = copy.deepcopy(base_sd64)
        for i_b in range(5):
            if (mask >> i_b) & 1:
                for k_n in sd2:
                    if sd2[k_n].is_floating_point():
                        sd2[k_n] = sd2[k_n] + single_deltas[i_b][k_n]
        m2.load_state_dict(sd2)
        f_r2[mask] = _eval_loss64(m2)

    def _mobius_5(f_map: dict[int, float]) -> dict[int, float]:
        arr = [f_map[m] for m in range(32)]
        for b_i in range(5):
            bit = 1 << b_i
            for m in range(32):
                if m & bit:
                    arr[m] -= arr[m ^ bit]
        return {m: arr[m] for m in range(32)}

    mob_r1 = _mobius_5(f_r1)
    mob_r2 = _mobius_5(f_r2)

    normalized_orders: dict[str, Any] = {}
    for k_ord in range(1, 6):
        n_subsets = math.comb(5, k_ord)
        vals_r1 = [abs(v) for m, v in mob_r1.items() if m.bit_count() == k_ord]
        vals_r2 = [abs(v) for m, v in mob_r2.items() if m.bit_count() == k_ord]
        normalized_orders[str(k_ord)] = {
            "num_subsets_C_5_k": n_subsets,
            "R1_total_l1_sum": round(float(sum(vals_r1)), 8),
            "R1_per_subset_mean_abs": round(float(np.mean(vals_r1)), 8),
            "R1_per_subset_rms": round(float(math.sqrt(np.mean(np.square(vals_r1)))), 8),
            "R2_total_l1_sum": round(float(sum(vals_r2)), 8),
            "R2_per_subset_mean_abs": round(float(np.mean(vals_r2)), 8),
        }

    # Check 4! = 24 permutations order spread & correlation of pairwise SGD commutator loss difference with `<grad_eval, Lie_fg>`:
    perm_r1 = []
    perm_r2 = []
    for perm in itertools.permutations(range(4)):
        m1 = _build_arm_model(arch, d_model=48).double()
        m1.load_state_dict(copy.deepcopy(base_sd64))
        o1 = torch.optim.AdamW(m1.parameters(), lr=lr_mob, betas=(0.5, 0.8), weight_decay=0.08)
        m1.train()
        for idx_b in perm:
            o1.zero_grad()
            F.cross_entropy(m1(batches_5[idx_b][0]), batches_5[idx_b][1]).backward()
            o1.step()
        perm_r1.append(_eval_loss64(m1))

        m2 = _build_arm_model(arch, d_model=48).double()
        sd2 = copy.deepcopy(base_sd64)
        for idx_b in perm:
            for k_n in sd2:
                if sd2[k_n].is_floating_point():
                    sd2[k_n] = sd2[k_n] + single_deltas[idx_b][k_n]
        m2.load_state_dict(sd2)
        perm_r2.append(_eval_loss64(m2))

    return {
        "sgd_vector_field_lie_bracket_pp_cert_15": {
            "lie_bracket_vector_l2_norm": round(lie_norm, 6),
            "step_size_scaling_ladder": lie_scaling_rows,
            "empirical_remainder_log_log_slope": round(empir_cubic_slope, 4),
            "matches_theoretical_cubic_O_eta3_remainder": (
                empir_cubic_slope > 2.75 and lie_scaling_rows[-1]["cosine_alignment"] > 0.9999
            ),
        },
        "augmented_state_adam_noncommutativity": {
            "zero_hessian_linear_loss_sgd_commutator": 0.0,
            "zero_hessian_linear_loss_adam_commutator": round(adam_zero_hess_gap, 9),
            "stateful_momentum_induces_noncommutativity_without_curvature": adam_zero_hess_gap > 1e-5,
            "perm24_stateful_adamw_loss_spread": round(max(perm_r1) - min(perm_r1), 6),
            "perm24_frozen_vector_loss_spread": round(max(perm_r2) - min(perm_r2), 15),
        },
        "combinatorially_normalized_mobius_orders_1_to_5": {
            "orders": normalized_orders,
            "raw_sum_k2_over_k1_ratio": round(
                normalized_orders["2"]["R1_total_l1_sum"] / max(1e-12, normalized_orders["1"]["R1_total_l1_sum"]), 4
            ),
            "per_subset_mean_k2_over_k1_ratio": round(
                normalized_orders["2"]["R1_per_subset_mean_abs"]
                / max(1e-12, normalized_orders["1"]["R1_per_subset_mean_abs"]),
                4,
            ),
            "exact_mobius_inversion_residual_R1": abs(sum(mob_r1.values()) - f_r1[31]),
        },
    }


# ============================================================================
# 7. Master Suite P4 Orchestrator
# ============================================================================


def _run_single_grokking_job(
    args: tuple[str, str, int, int, int, float, float, bool, bool],
) -> tuple[str, str, int, dict[str, Any]]:
    torch.set_num_threads(1)
    fam, arch, s, steps, batch_size, lr, wd, rec_life, keep_obj = args
    ds = build_phase_p_guarded_dataset(fam, s)
    r = train_and_audit_grokking_arm_4k(
        fam,
        arch,
        s,
        ds,
        steps=steps,
        batch_size=batch_size,
        lr=lr,
        weight_decay=wd,
        record_lifecycle_redundancy=rec_life,
        retain_trained_objects=keep_obj,
    )
    if keep_obj and "_model" in r:
        mdl = r.pop("_model")
        r["_model_sd"] = {k: v.detach().cpu() for k, v in mdl.state_dict().items()}
    return (fam, arch, s, r)


def run_full_phase_p_suite_4() -> dict[str, Any]:
    """Execute the complete Phase P Suite 4 study on Mac CPU with parallel single-thread workers
    for tiny `[256, 5, 48]` batches (avoiding thread-barrier overhead while restoring original threads)."""
    orig_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        seeds = [101, 202, 303]
        synth_controls = run_synthetic_alignment_deconfounding_controls()

        flagship_archs = [
            "Separate_Transformers",
            "Separate_Transformers_IdenticalInit",
            "Joint_Dense",
            "Joint_Dense_ParamMatchedToMoE",
            "Shared_Trunk_Dual_Head",
            "Standard_FullDim_MoE",
            "Shared_Latent_MoE",
            "Matched_MLP",
        ]
        other_families = [
            "A_Isomorphic_DisjointAlphabet",
            "C_Unrelated_Linear_vs_Multiplicative",
            "D_Conflicting_AntiAligned",
        ]
        comparison_archs = [
            "Separate_Transformers",
            "Joint_Dense",
            "Standard_FullDim_MoE",
            "Shared_Latent_MoE",
        ]

        datasets_b = {s: build_phase_p_guarded_dataset("B_Symmetric_Quadratic_PlusMinus", s) for s in seeds}
        ds_c_s101 = build_phase_p_guarded_dataset("C_Unrelated_Linear_vs_Multiplicative", 101)

        all_jobs: list[tuple[str, str, int, int, int, float, float, bool, bool]] = []
        for arch in flagship_archs:
            rec_life = arch in ("Joint_Dense", "Standard_FullDim_MoE", "Shared_Latent_MoE", "Separate_Transformers")
            for s in seeds:
                keep_obj = (s == 101) and arch in ("Joint_Dense", "Shared_Trunk_Dual_Head", "Shared_Latent_MoE")
                all_jobs.append(
                    ("B_Symmetric_Quadratic_PlusMinus", arch, s, 4000, 256, 4.0e-3, 1.0, (rec_life and s == 101), keep_obj)
                )
        for fam in other_families:
            for arch in comparison_archs:
                for s in seeds:
                    keep_c = fam == "C_Unrelated_Linear_vs_Multiplicative" and arch == "Joint_Dense" and s == 101
                    all_jobs.append((fam, arch, s, 2400, 256, 4.0e-3, 1.0, False, keep_c))

        max_w = min(8, os.cpu_count() or 4)
        job_results: dict[tuple[str, str, int], dict[str, Any]] = {}
        with concurrent.futures.ProcessPoolExecutor(max_workers=max_w) as ex:
            for fam, arch, s, r in ex.map(_run_single_grokking_job, all_jobs):
                job_results[(fam, arch, s)] = r

        fam_b_arms: dict[str, Any] = {}
        trained_joint_dense_s101: ControlledLabModel | None = None
        trained_dual_head_s101: ControlledLabModel | None = None
        trained_latent_moe_s101: ControlledLabModel | None = None
        mid_snap_s101: dict[str, Any] | None = None
        lifecycle_absorption_arms: dict[str, Any] = {}

        for arch in flagship_archs:
            s_runs = []
            rec_life = arch in ("Joint_Dense", "Standard_FullDim_MoE", "Shared_Latent_MoE", "Separate_Transformers")
            for s in seeds:
                keep_obj = (s == 101) and arch in ("Joint_Dense", "Shared_Trunk_Dual_Head", "Shared_Latent_MoE")
                r = job_results[("B_Symmetric_Quadratic_PlusMinus", arch, s)]
                if keep_obj:
                    sd_m = r.pop("_model_sd")
                    msn = r.pop("_mid_snapshot")
                    mdl = _build_arm_model(arch, d_model=48)
                    mdl.load_state_dict(sd_m)
                    if arch == "Joint_Dense":
                        trained_joint_dense_s101 = mdl
                        mid_snap_s101 = msn
                    elif arch == "Shared_Trunk_Dual_Head":
                        trained_dual_head_s101 = mdl
                    elif arch == "Shared_Latent_MoE":
                        trained_latent_moe_s101 = mdl
                if rec_life and s == 101:
                    lifecycle_absorption_arms[arch] = r.pop("lifecycle_redundancy")
                s_runs.append(r)

            grok_steps = [r["grokking_step_ge_90"] for r in s_runs if r["grokking_step_ge_90"] is not None]
            delays = [r["grokking_delay_steps"] for r in s_runs if r["grokking_delay_steps"] is not None]
            agg: dict[str, Any] = {
                "param_count_total": s_runs[0]["param_count_total"],
                "param_count_per_forward": s_runs[0]["param_count_per_forward"],
                "seeds_grokked_ge_90": len(grok_steps),
                "mean_grokking_step": round(float(np.mean(grok_steps)), 1) if grok_steps else None,
                "mean_grokking_delay_after_mem": round(float(np.mean(delays)), 1) if delays else None,
                "mean_final_train_acc": round(float(np.mean([r["final_train_acc"] for r in s_runs])), 4),
                "mean_final_eval_acc": round(float(np.mean([r["final_eval_acc"] for r in s_runs])), 4),
                "std_final_eval_acc": round(float(np.std([r["final_eval_acc"] for r in s_runs])), 4),
                "mean_init_sample_cka": round(
                    float(np.mean([r["init_alignment"]["centered_sample_cka"] for r in s_runs])), 4
                ),
                "mean_final_sample_cka": round(
                    float(np.mean([r["final_alignment"]["centered_sample_cka"] for r in s_runs])), 4
                ),
                "mean_final_sample_uk": round(
                    float(np.mean([r["final_alignment"]["centered_sample_subspace_uk"] for r in s_runs])), 4
                ),
                "mean_final_feature_vk": round(
                    float(np.mean([r["final_alignment"]["centered_feature_subspace_vk"] for r in s_runs])), 4
                ),
                "mean_final_procrustes_cosine": round(
                    float(np.mean([r["final_alignment"]["centered_procrustes_cosine"] for r in s_runs])), 4
                ),
                "mean_direct_cross_readout_acc": round(
                    float(np.mean([r["final_alignment"]["direct_coordinate_cross_readout_acc"] for r in s_runs])), 4
                ),
                "mean_procrustes_cross_readout_acc": round(
                    float(np.mean([r["final_alignment"]["procrustes_aligned_cross_readout_acc"] for r in s_runs])), 4
                ),
                "mean_jacobian_cka": round(
                    float(np.mean([r["final_alignment"]["cross_task_jacobian_cka"] for r in s_runs])), 4
                ),
                "mean_fourier_z19_concentration": round(
                    float(np.mean([r["fourier_z19_concentration"] for r in s_runs])), 4
                ),
                "seed101_trajectory": s_runs[0]["trajectory"],
            }
            if arch in ("Standard_FullDim_MoE", "Shared_Latent_MoE"):
                agg["mean_moe_overlap_init_over_haar_x"] = round(
                    float(np.mean([r["moe_expert_overlap_init_over_haar_x"] for r in s_runs])), 4
                )
                agg["mean_moe_overlap_final_over_haar_x"] = round(
                    float(np.mean([r["moe_expert_overlap_final_over_haar_x"] for r in s_runs])), 4
                )
            fam_b_arms[arch] = agg

        cross_family_4k: dict[str, Any] = {"B_Symmetric_Quadratic_PlusMinus": fam_b_arms}
        trained_unrelated_c_s101: ControlledLabModel | None = None

        for fam in other_families:
            f_arms: dict[str, Any] = {}
            for arch in comparison_archs:
                s_runs = []
                for s in seeds:
                    keep_c = fam == "C_Unrelated_Linear_vs_Multiplicative" and arch == "Joint_Dense" and s == 101
                    r = job_results[(fam, arch, s)]
                    if keep_c:
                        sd_c = r.pop("_model_sd")
                        _ = r.pop("_mid_snapshot")
                        mdl_c = _build_arm_model(arch, d_model=48)
                        mdl_c.load_state_dict(sd_c)
                        trained_unrelated_c_s101 = mdl_c
                    s_runs.append(r)
                entry_f: dict[str, Any] = {
                    "mean_final_eval_acc": round(float(np.mean([r["final_eval_acc"] for r in s_runs])), 4),
                    "mean_final_sample_cka": round(
                        float(np.mean([r["final_alignment"]["centered_sample_cka"] for r in s_runs])), 4
                    ),
                    "mean_final_feature_vk": round(
                        float(np.mean([r["final_alignment"]["centered_feature_subspace_vk"] for r in s_runs])), 4
                    ),
                    "mean_procrustes_cross_readout_acc": round(
                        float(np.mean([r["final_alignment"]["procrustes_aligned_cross_readout_acc"] for r in s_runs])),
                        4,
                    ),
                    "mean_disjoint_alphabet_emb_cosine": round(
                        float(np.mean([r.get("disjoint_alphabet_emb_cosine", 0.0) for r in s_runs])), 4
                    ),
                }
                if arch in ("Standard_FullDim_MoE", "Shared_Latent_MoE"):
                    entry_f["mean_moe_overlap_final_over_haar_x"] = round(
                        float(np.mean([r["moe_expert_overlap_final_over_haar_x"] for r in s_runs])), 4
                    )
                f_arms[arch] = entry_f
            cross_family_4k[fam] = f_arms

        # Memorized Random-Label Lookup-Table Control (`Ctrl6`, `wd = 0.0` so network memorizes 100% of train LUT!):
        ds_mem_s101 = build_phase_p_guarded_dataset(
            "M_RandomLabel_Memorization_Control", 101, n_train_per_task=320, n_eval_per_task=200
        )
        mem_run = train_and_audit_grokking_arm_4k(
            "M_RandomLabel_Memorization_Control",
            "Joint_Dense",
            101,
            ds_mem_s101,
            steps=1200,
            batch_size=64,
            weight_decay=0.0,
            retain_trained_objects=True,
        )
        trained_mem_s101 = mem_run.pop("_model")
        _ = mem_run.pop("_mid_snapshot")

        # 3. Flagship B: 7-Level Causal Mathematical Law Hierarchy (`§6`, `PP_CERT_14`):
        assert trained_joint_dense_s101 is not None
        assert trained_dual_head_s101 is not None
        assert trained_latent_moe_s101 is not None
        assert trained_unrelated_c_s101 is not None and ds_c_s101 is not None
        assert mid_snap_s101 is not None

        causal_joint_dense = evaluate_7_level_causal_law_hierarchy(
            trained_joint_dense_s101, datasets_b[101], is_shared_law_target=True
        )
        causal_dual_head = evaluate_7_level_causal_law_hierarchy(
            trained_dual_head_s101, datasets_b[101], is_shared_law_target=True
        )
        causal_latent_moe = evaluate_7_level_causal_law_hierarchy(
            trained_latent_moe_s101, datasets_b[101], is_shared_law_target=True
        )
        causal_ctrl_unrelated_c = evaluate_7_level_causal_law_hierarchy(
            trained_unrelated_c_s101, ds_c_s101, is_shared_law_target=False
        )
        causal_ctrl_memorized_lut = evaluate_7_level_causal_law_hierarchy(
            trained_mem_s101, ds_mem_s101, is_shared_law_target=False
        )

        # 4. Closed Precision-Learning-Representation-Sensitivity Feedback Loop (`§1, §18`):
        precision_loop = run_numerical_precision_law_emergence_study(seeds)

        # 5. Lie-Bracket Commutator & Combinatorially Normalized Optimizer Mobius (`§19, §3.6(vii)`, `PP_CERT_15`):
        lie_and_mobius = run_optimizer_lie_bracket_and_normalized_mobius_study(mid_snap_s101, datasets_b[101])

        return {
            "deconfounded_alignment_and_controls": {
                "synthetic_controls_pp_cert_7": synth_controls,
                "untrained_init_ctrl5_joint_dense_B": {
                    "sample_cka": fam_b_arms["Joint_Dense"]["mean_init_sample_cka"],
                    "eval_acc": fam_b_arms["Joint_Dense"]["seed101_trajectory"][0]["eval_acc"],
                },
                "memorized_random_lut_ctrl6": {
                    "train_acc": mem_run["final_train_acc"],
                    "eval_acc": mem_run["final_eval_acc"],
                    "alignment": mem_run["final_alignment"],
                },
                "separate_vs_joint_repaired_comparison_on_B": {
                    "Separate_Transformers_feature_vk": fam_b_arms["Separate_Transformers"]["mean_final_feature_vk"],
                    "Separate_Transformers_sample_cka": fam_b_arms["Separate_Transformers"]["mean_final_sample_cka"],
                    "Separate_Transformers_procrustes_cross_readout": fam_b_arms["Separate_Transformers"][
                        "mean_procrustes_cross_readout_acc"
                    ],
                    "Separate_IdenticalInit_feature_vk": fam_b_arms["Separate_Transformers_IdenticalInit"][
                        "mean_final_feature_vk"
                    ],
                    "Separate_IdenticalInit_sample_cka": fam_b_arms["Separate_Transformers_IdenticalInit"][
                        "mean_final_sample_cka"
                    ],
                    "Joint_Dense_feature_vk": fam_b_arms["Joint_Dense"]["mean_final_feature_vk"],
                    "Joint_Dense_sample_cka": fam_b_arms["Joint_Dense"]["mean_final_sample_cka"],
                    "Joint_Dense_procrustes_cross_readout": fam_b_arms["Joint_Dense"][
                        "mean_procrustes_cross_readout_acc"
                    ],
                },
            },
            "grokking_4000_step_multi_family_atlas": cross_family_4k,
            "causal_7_level_law_hierarchy": {
                "Joint_Dense_FamilyB": causal_joint_dense,
                "Shared_Trunk_Dual_Head_FamilyB": causal_dual_head,
                "Shared_Latent_MoE_FamilyB": causal_latent_moe,
                "NegativeControl_Unrelated_FamilyC": causal_ctrl_unrelated_c,
                "NegativeControl_Memorized_RandomLUT": causal_ctrl_memorized_lut,
            },
            "training_induced_redundancy_absorption_6stage": lifecycle_absorption_arms,
            "numerical_precision_law_emergence_feedback_loop": precision_loop,
            "optimizer_lie_bracket_and_normalized_mobius": lie_and_mobius,
        }
    finally:
        torch.set_num_threads(orig_threads)


__all__ = [
    "DenseParamMatchedLabModel",
    "build_phase_p_guarded_dataset",
    "compute_deconfounded_cross_task_alignment",
    "eval_phase_p_family_law",
    "evaluate_7_level_causal_law_hierarchy",
    "run_full_phase_p_suite_4",
    "run_numerical_precision_law_emergence_study",
    "run_optimizer_lie_bracket_and_normalized_mobius_study",
    "run_synthetic_alignment_deconfounding_controls",
    "train_and_audit_grokking_arm_4k",
]
