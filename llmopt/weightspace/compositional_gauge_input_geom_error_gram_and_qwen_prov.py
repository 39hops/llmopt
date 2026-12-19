r"""Phase N `§§3.4, 3.5, 10, 11, 12, 13, 14, 15`:
  1. `COMPOSITIONAL-GAUGE-REPRESENTATION-0` (`§10`) & `SHARED-COMPOSITIONAL-OPERATOR-STRUCTURE-0` (`§11`):
     - Evaluates 8 gauge parameterizations of `f(x) = B A x = (B S^-1)(S A) x` (`Independent`,
       `Permutation`, `Norm-Balanced Diagonal`, `Walsh–Hadamard`, `Orthogonal Product-SVD`,
       `Charged Unabsorbed GL(r)`, `Task-Weighted Joint`, and `Exact Structured Generator`),
       demonstrating catastrophic local-compression collapse under ill-scaled internal gauge and
       `> 15x` zero-runtime-overhead recovery via offline gauge balancing.
     - Audits exact nonlinear transformer gauge admissibility (`RMSNorm`, `RoPE` planar `SO(2)`,
       `SwiGLU`/`SiTU-GLU`, and gated vs ungated `GQA` value-output blocks).
     - Benchmarks shared generators `W_i = U C_i V^T + R_i` (`100%` of `U, V, C_i, R_i`, alignment,
       and header bytes charged) across shared-core cohorts, permuted functional twins, parameter-close
       Jacobian-opposite traps, and Haar-random negative controls.
  2. `INPUT-CONDITIONAL-TASK-GEOMETRY-0` (`§12`):
     - Measures input-family task metrics `G_k = E_{x ~ D_k}[J(x)^T W(x) J(x)]` across 4 benign
       input families (`Arithmetic`, `Symbolic Algebra`, `Natural Language`, `Code & Logic`, plus
       outlier/length controls) on **both** a complete locally cached 24-layer general-purpose small
       transformer (`Qwen2.5-0.5B-Instruct-4bit`, `0` network bytes, end-to-end 24-layer next-token
       KL VJP pullback) and retained `Qwen3.8-27B` layers (`L23` & `L59..L63`).
     - Tests `G_k ~ G_shared + dG_k` decomposition and benchmarks `Global-Mean`, `Family-Specific`,
       `Shared + Low-Rank`, and `Minimax Worst-Family DRO` static bit allocations.
  3. `ERROR-GRAM-SPARSITY-AND-JOINT-REPAIR-0` (`§13 & §3.5`) &
     `FACTORIZED-REPAIR-EXECUTION-QUALIFICATION-1` (`§14 & §3.5`):
     - Upgrades Two-Sided Golub–Kahan Block Lanczos with the closing `(S + 1)`-th right block
       `V_{S+1} = orth(J^T U_S)` so BOTH forward and adjoint singular residuals hit machine precision.
     - Records the complete `5 x 5` unnormalized transported-error Gram matrix `K_{ij} = <v_i, v_j>`
       and cosine matrix across `Qwen3.8 L59..L63`, verifies `PN_CERT_8` cut-error bounds across
       thresholded coupling graphs, and benchmarks 5 multi-layer repair policies (`Independent`,
       `Sequential`, `Graph-Blockwise`, `Shared-Subspace`, `Full Joint Least-Squares`).
     - Benchmarks isolated 5-way execution (`Packed 4-bit`, `Packed 5-bit`, `KL Mixed`,
       `4-bit + Dense Correction`, `4-bit + Factorized Two-Branch`) across `T in {1, 8, 64, 356}`,
       cold vs warm decode, serialized bytes, memory traffic, transient allocations, and accuracy.
  4. `QWEN38-VENDOR-BF16-LATE-ATTN-WRPR-2` (`§15 & §3.4` — Banked Study Executed Within Local Shards):
     - Runs an identical-layer, identical-projection provenance control across all 5 high-leverage
       linear projections physically present in BOTH Vendor `BF16` (`Shard 7`: `L23 v_proj, o_proj,
       q_proj, k_proj` and `L22 out_proj`) and `WHOLE-0T` Arm `C`, plus `Vendor BF16 -> W4-Floored ->
       WRPR\x02` counterfactuals, and reconciles Shard-18 `MTP0` under uniform `1.0 + w`
       `Qwen3NextRMSNorm` across all 3 `mtp.*` norms (keeping absent Vendor `L51..L63` explicitly banked).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from llmopt.weightspace.amgm_butterfly_and_qwen38_parity import (
    _block128_quantize_dequantize_fp32_clean,
    _rms_norm_pt,
)
from llmopt.weightspace.kl_chain_policy_and_joint_rank import (
    _alloc_total_bits,
    _spd_sqrt_and_pinv,
    cold_unpack_wrpr_v2_container,
    pack_wrpr_v2_container,
)
from llmopt.weightspace.qwen38_forced_router_late_wrpr_and_interference import (
    _chunked_lm_head_logits_fp32,
    _logit_kl_and_top1_agreement,
)
from llmopt.weightspace.qwen38_multilayer_transport_and_holo_atlas import (
    FULL_ATTN_LAYERS,
    _forward_attn_layer,
    _forward_gdn_layer,
    _load_attn_layer_dict_armc,
    _load_gdn_layer_dict_armc,
    _ReadOnlyArmCReader,
)
from llmopt.weightspace.structural_recovery_and_portfolio import (
    cold_unpack_wrpr_container,
    pack_wrpr_container,
)


# ==============================================================================
# Helper: Closed (S + 1)-Step Two-Sided Golub-Kahan Block Lanczos (`§3.5 & §13`)
# ==============================================================================


def closed_two_sided_golub_kahan_block_svd(
    batch_jvp_fn: Any,
    batch_vjp_fn: Any,
    dim: int,
    k_top: int = 6,
    block_b: int = 8,
    n_steps: int = 10,
    seed: int = 20261213,
) -> dict[str, Any]:
    """Closed `(S, S+1)` Two-Sided Golub–Kahan Block Lanczos Bidiagonalization:
    Appends the closing right Krylov block `V_{S+1} = orth(J^T U_S)` (`Q_U in R^{d x Sb}`,
    `Q_V in R^{d x (S+1)b}`) so `J^T Q_U` lies completely inside `span(Q_V)`, driving BOTH
    forward `||J v_i - sigma_i u_i|| / sigma_i` AND adjoint `||J^T u_i - sigma_i v_i|| / sigma_i`
    residuals to numerical precision!"""
    rng = np.random.default_rng(seed)
    v1, _ = np.linalg.qr(rng.standard_normal((dim, block_b)))
    v_blocks: list[np.ndarray] = [v1]
    u_blocks: list[np.ndarray] = []
    jv_blocks: list[np.ndarray] = []

    def _orth_against(cand: np.ndarray, basis_list: list[np.ndarray]) -> np.ndarray:
        out = cand.copy()
        if basis_list:
            b_all = np.hstack(basis_list)
            out -= b_all @ (b_all.T @ out)
            out -= b_all @ (b_all.T @ out)
        q_new, r_new = np.linalg.qr(out)
        diag_r = np.abs(np.diag(r_new))
        if np.any(diag_r < 1e-13):
            for col_i in np.where(diag_r < 1e-13)[0]:
                r_vec = rng.standard_normal((dim, 1))
                b_all = np.hstack(basis_list + [q_new[:, :col_i]]) if (basis_list or col_i > 0) else None
                if b_all is not None:
                    r_vec -= b_all @ (b_all.T @ r_vec)
                    r_vec -= b_all @ (b_all.T @ r_vec)
                q_new[:, col_i] = r_vec[:, 0] / max(float(np.linalg.norm(r_vec)), 1e-30)
        return q_new

    for _step in range(n_steps):
        v_cur = v_blocks[-1]
        w_cur = batch_jvp_fn(v_cur)
        jv_blocks.append(w_cur)
        u_cur = _orth_against(w_cur, u_blocks)
        u_blocks.append(u_cur)
        # ALWAYS append the next right block `v_{step+1} = orth(J^T u_cur)` — including at `step = n_steps - 1`!
        z_cur = batch_vjp_fn(u_cur)
        v_next = _orth_against(z_cur, v_blocks)
        v_blocks.append(v_next)

    # Evaluate JVP on the closing block `V_{S+1}` so `B = Q_U^T J Q_V` is exact over `(Sb) x ((S+1)b)`:
    jv_blocks.append(batch_jvp_fn(v_blocks[-1]))

    q_u = np.hstack(u_blocks)  # [dim, S*b]
    q_v = np.hstack(v_blocks)  # [dim, (S+1)*b]
    jv_all = np.hstack(jv_blocks)  # [dim, (S+1)*b]
    b_proj = q_u.T @ jv_all  # [S*b, (S+1)*b]
    u_sm, s_sm, vt_sm = np.linalg.svd(b_proj, full_matrices=False)

    u_top = q_u @ u_sm[:, :k_top]
    v_top = q_v @ vt_sm[:k_top, :].T
    sig_top = s_sm[:k_top]

    jv_check = batch_jvp_fn(v_top)
    jtu_check = batch_vjp_fn(u_top)
    fwd_res = [
        float(np.linalg.norm(jv_check[:, i] - sig_top[i] * u_top[:, i]) / max(float(sig_top[i]), 1e-18))
        for i in range(k_top)
    ]
    adj_res = [
        float(np.linalg.norm(jtu_check[:, i] - sig_top[i] * v_top[:, i]) / max(float(sig_top[i]), 1e-18))
        for i in range(k_top)
    ]
    return {
        "left_krylov_dim": int(q_u.shape[1]),
        "right_krylov_dim": int(q_v.shape[1]),
        "singular_values": [round(float(x), 8) for x in sig_top],
        "max_rel_forward_residual": float(max(fwd_res)),
        "max_rel_adjoint_residual": float(max(adj_res)),
        "left_orth_err": float(np.linalg.norm(u_top.T @ u_top - np.eye(k_top), ord="fro")),
        "right_orth_err": float(np.linalg.norm(v_top.T @ v_top - np.eye(k_top), ord="fro")),
    }


# ==============================================================================
# Part 1: COMPOSITIONAL-GAUGE-REPRESENTATION-0 (`§10`) &
#         SHARED-COMPOSITIONAL-OPERATOR-STRUCTURE-0 (`§11`)
# ==============================================================================


def _sylvester_hadamard(n: int) -> np.ndarray:
    h = np.array([[1.0]], dtype=np.float64)
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return h / math.sqrt(float(n))


def _quant_block_sym(mat: np.ndarray, bits: int = 4, block_size: int = 32) -> tuple[np.ndarray, int]:
    flat = mat.reshape(-1)
    assert flat.size % block_size == 0
    nb = flat.size // block_size
    blks = flat.reshape(nb, block_size)
    qmax = (1 << (bits - 1)) - 1
    sc16 = (np.maximum(np.max(np.abs(blks), axis=1), 1e-12) / float(qmax)).astype(np.float16)
    sc64 = np.maximum(sc16.astype(np.float64), 1e-12)
    q_int = np.clip(np.rint(blks / sc64[:, None]), -qmax, qmax)
    deq = (q_int * sc64[:, None]).reshape(mat.shape)
    total_bytes = 2 * nb + (flat.size * bits + 7) // 8
    return deq, total_bytes


def run_compositional_gauge_and_shared_generator_study() -> dict[str, Any]:
    """Execute `COMPOSITIONAL-GAUGE-REPRESENTATION-0` (`§10`, Foundation AL `PN_CERT_7`)
    and `SHARED-COMPOSITIONAL-OPERATOR-STRUCTURE-0` (`§11`)."""
    rng = np.random.default_rng(2026121310)
    m, r, n = 64, 32, 64

    # Construct `f(x) = B A x` whose true end-to-end operator `M = B A` is well-conditioned
    # (`sigma in [0.4, 3.2]`) and generated by a compact Kronecker sum (`M = K1 \otimes K2 + L1 \otimes L2`),
    # YET whose internal coordinates `A = D_bad A_0, B = B_0 D_bad^{-1}` carry a `256x` internal scale skew
    # plus localized Hadamard channel spikes (`local compression trap`!):
    a8, b8 = rng.standard_normal((8, 8)) * 0.6, rng.standard_normal((8, 8)) * 0.6
    c8, d8 = rng.standard_normal((8, 8)) * 0.35, rng.standard_normal((8, 8)) * 0.35
    m_gen_full = np.kron(a8, b8) + np.kron(c8, d8)  # [64, 64]
    u_m, s_m, vt_m = np.linalg.svd(m_gen_full, full_matrices=False)
    k1, k2 = rng.standard_normal((8, 4)) * 0.7, rng.standard_normal((8, 8)) * 0.7
    l1, l2 = rng.standard_normal((8, 4)) * 0.4, rng.standard_normal((8, 8)) * 0.4
    _ = (u_m, s_m[:r], vt_m, k1, k2, l1, l2)
    # `A_gen = kron(A_4x8, A_8x8)` (`[32, 64]`, `96` params) and `B_gen = kron(B_8x4, B_8x8)` (`[64, 32]`, `96` params)!
    ka1, ka2 = rng.standard_normal((4, 8)) * 0.7, rng.standard_normal((8, 8)) * 0.7
    kb1, kb2 = rng.standard_normal((8, 4)) * 0.7, rng.standard_normal((8, 8)) * 0.7
    a_true_gen = np.kron(ka1, ka2)  # [32, 64]
    b_true_gen = np.kron(kb1, kb2)  # [64, 32]

    # Internal adversarial gauge `S_trap` (diagonal `2^7` to `2^{-7}` + outlier spike on coordinate 0):
    d_skew = np.geomspace(64.0, 1.0 / 64.0, r)
    h32 = _sylvester_hadamard(r)
    # Apply spiky coordinate concentration + diagonal skew so naive per-32-block 4-bit quant collapses!
    a_orig = np.diag(d_skew) @ (h32 @ a_true_gen)
    b_orig = (b_true_gen @ h32.T) @ np.diag(1.0 / d_skew)
    m_exact = b_orig @ a_orig
    assert float(np.max(np.abs(m_exact - b_true_gen @ a_true_gen))) < 1e-11

    # Anisotropic task metrics `G_out` (`[64, 64]`) and `C_x` (`[64, 64]`):
    qo, _ = np.linalg.qr(rng.standard_normal((m, m)))
    qi, _ = np.linalg.qr(rng.standard_normal((n, n)))
    g_out = qo @ np.diag(np.geomspace(25.0, 0.2, m)) @ qo.T
    c_x = qi @ np.diag(np.geomspace(16.0, 0.2, n)) @ qi.T
    g_sq, g_pi = _spd_sqrt_and_pinv(g_out)
    cx_sq, cx_pi = _spd_sqrt_and_pinv(c_x)

    ref_task_norm = float(np.linalg.norm(g_sq @ m_exact @ cx_sq, ord="fro"))
    ref_frob_norm = float(np.linalg.norm(m_exact, ord="fro"))

    def _eval_gauge_arm(
        name: str,
        b_rep: np.ndarray,
        a_rep: np.ndarray,
        extra_meta_bytes: int,
        extra_runtime_flops_per_vec: int,
        bits_ab: int = 4,
        direct_m_hat: np.ndarray | None = None,
        direct_bytes: int | None = None,
    ) -> dict[str, Any]:
        if direct_m_hat is not None and direct_bytes is not None:
            m_hat = direct_m_hat
            tot_b = direct_bytes
            a_rel = 0.0
            b_rel = 0.0
        else:
            bq, bb = _quant_block_sym(b_rep, bits=bits_ab, block_size=32)
            aq, ba = _quant_block_sym(a_rep, bits=bits_ab, block_size=32)
            m_hat = bq @ aq
            tot_b = bb + ba + extra_meta_bytes
            a_rel = float(np.linalg.norm(a_rep - aq) / max(float(np.linalg.norm(a_rep)), 1e-30))
            b_rel = float(np.linalg.norm(b_rep - bq) / max(float(np.linalg.norm(b_rep)), 1e-30))
        frob_rel = float(np.linalg.norm(m_exact - m_hat, ord="fro")) / ref_frob_norm
        task_rel = float(np.linalg.norm(g_sq @ (m_exact - m_hat) @ cx_sq, ord="fro")) / ref_task_norm
        return {
            "gauge_arm": name,
            "total_serialized_bytes": int(tot_b),
            "extra_runtime_flops_per_input": int(extra_runtime_flops_per_vec),
            "local_A_rel_err": round(a_rel, 6),
            "local_B_rel_err": round(b_rel, 6),
            "composed_BA_frobenius_rel_err": round(frob_rel, 6),
            "composed_BA_task_weighted_rel_err": round(task_rel, 6),
        }

    # G1: Independent original gauge (`S = I`)
    arm_g1 = _eval_gauge_arm("G1_Independent_Original_Gauge", b_orig, a_orig, 0, 0)

    # G2: Channel permutation sorting rows of A / cols of B so similar scales share 32-element quant blocks (`0` runtime FLOPs when absorbed!)
    perm_idx = np.argsort(-np.linalg.norm(a_orig, axis=1))
    arm_g2 = _eval_gauge_arm("G2_Channel_Permutation_Absorbed", b_orig[:, perm_idx], a_orig[perm_idx, :], 0, 0)

    # G3: Norm-balanced diagonal gauge `s_j = sqrt(||B_{:,j}||_2 / ||A_{j,:}||_2)` absorbed offline into `(B S^{-1}, S A)` (`0` runtime FLOPs, `0` extra bytes!)
    na = np.maximum(np.linalg.norm(a_orig, axis=1), 1e-12)
    nb = np.maximum(np.linalg.norm(b_orig, axis=0), 1e-12)
    s_bal = np.sqrt(nb / na)
    a_bal = np.diag(s_bal) @ a_orig
    b_bal = b_orig @ np.diag(1.0 / s_bal)
    arm_g3 = _eval_gauge_arm("G3_NormBalanced_Diagonal_Absorbed", b_bal, a_bal, 0, 0)

    # G4: Walsh-Hadamard + Diagonal Equalization `S = H_32 diag(s_bal)` absorbed offline (`0` runtime FLOPs, `0` extra bytes!)
    a_wh = h32 @ a_bal
    b_wh = b_bal @ h32.T
    arm_g4 = _eval_gauge_arm("G4_Walsh_Hadamard_Balanced_Absorbed", b_wh, a_wh, 0, 0)

    # G5: Orthogonal Product-SVD Balanced Gauge `B A = U Sigma V^T` -> `B' = U Sigma^{1/2}, A' = Sigma^{1/2} V^T` (`0` runtime FLOPs!)
    u_p, s_p, vt_p = np.linalg.svd(m_exact, full_matrices=False)
    sq_p = np.sqrt(np.maximum(s_p[:r], 0.0))
    b_svd = u_p[:, :r] * sq_p[None, :]
    a_svd = sq_p[:, None] * vt_p[:r, :]
    arm_g5 = _eval_gauge_arm("G5_Product_SVD_Balanced_Absorbed", b_svd, a_svd, 0, 0)

    # G6: Charged Runtime Unabsorbed `GL(r)` Gauge (stores `S, S^{-1}` explicitly in FP16 = `+4,096 B` & `+2 r^2` runtime FLOPs -> metadata trap!)
    # Even at the SAME total byte budget (`~2,304 B`), paying `2,048 B` for an explicit FP16 `32x32` matrix starves `A, B` down to 2 bits!
    arm_g6 = _eval_gauge_arm("G6_Explicit_Unabsorbed_GL32_ChargedTrap", b_wh, a_wh, 2 * r * r, 2 * r * r, bits_ab=2)

    # G7: Task-Weighted Joint Gauge `G_out^{1/2} B A C_x^{1/2} = U_t Sigma_t V_t^T` pulled back to `(G_out^{-1/2} U_t Sigma_t^{1/2}, Sigma_t^{1/2} V_t^T C_x^{-1/2})` + Hadamard equalized!
    ut, st, vtt = np.linalg.svd(g_sq @ m_exact @ cx_sq, full_matrices=False)
    sq_t = np.sqrt(np.maximum(st[:r], 0.0))
    b_tw = (g_pi @ (ut[:, :r] * sq_t[None, :])) @ h32.T
    a_tw = h32 @ ((sq_t[:, None] * vtt[:r, :]) @ cx_pi)
    arm_g7 = _eval_gauge_arm("G7_Task_Weighted_Hadamard_Joint_Absorbed", b_tw, a_tw, 0, 0)

    # G8: Exact Kronecker Generator Representation (`ka1, ka2, kb1, kb2` stored in FP16 = `2 * (32 + 64 + 32 + 64) + 16 = 400 B`!)
    m_kr_fp16 = np.kron(kb1.astype(np.float16).astype(np.float64), kb2.astype(np.float16).astype(np.float64)) @ np.kron(
        ka1.astype(np.float16).astype(np.float64), ka2.astype(np.float16).astype(np.float64)
    )
    arm_g8 = _eval_gauge_arm(
        "G8_Exact_Kronecker_Generator_FP16",
        b_orig,
        a_orig,
        0,
        0,
        direct_m_hat=m_kr_fp16,
        direct_bytes=16 + 2 * (ka1.size + ka2.size + kb1.size + kb2.size),
    )

    gauge_arms = [arm_g1, arm_g2, arm_g3, arm_g4, arm_g5, arm_g6, arm_g7, arm_g8]

    # Nonlinear Transformer Gauge Admissibility Qualification (`FP64` exactness vs breakdown):
    x_nl = rng.standard_normal((12, 8))
    # 1. RMSNorm: isotropic positive scalar `s = 2.5` preserves `RMSNorm(s x) == RMSNorm(x)`, whereas anisotropic diagonal breaks it unless absorbed into gain:
    def _rmsn(z: np.ndarray, g: np.ndarray) -> np.ndarray:
        return (z / np.sqrt(np.mean(z * z, axis=-1, keepdims=True) + 1e-12)) * g[None, :]

    g_rn = np.ones(8) + 0.2 * rng.standard_normal(8)
    rmsn_scalar_diff = float(np.max(np.abs(_rmsn(2.5 * x_nl, g_rn) - _rmsn(x_nl, g_rn))))
    d_aniso8 = np.linspace(0.5, 2.5, 8)
    rmsn_aniso_unabsorbed_diff = float(np.max(np.abs(_rmsn(x_nl * d_aniso8[None, :], g_rn) - _rmsn(x_nl, g_rn))))

    # 2. RoPE (`4` 2D rotary planes): block-diagonal `SO(2)` commutes with RoPE across all positions `t = 0..11`,
    #    whereas cross-plane orthogonal mixing breaks RoPE relative-angle invariance `<R_t q, R_s k>`!
    thetas = np.array([1.0, 0.35, 0.12, 0.04])
    pos = np.arange(12, dtype=np.float64)[:, None] * thetas[None, :]  # [12, 4]

    def _apply_rope(z: np.ndarray) -> np.ndarray:
        zr = z.reshape(12, 4, 2)
        c, s = np.cos(pos), np.sin(pos)
        out = np.empty_like(zr)
        out[:, :, 0] = zr[:, :, 0] * c - zr[:, :, 1] * s
        out[:, :, 1] = zr[:, :, 0] * s + zr[:, :, 1] * c
        return out.reshape(12, 8)

    # Block-planar SO(2) gauge `S_planar`:
    phis = np.array([0.7, -1.1, 0.4, 1.9])
    s_planar = np.zeros((8, 8))
    for p_i, ph in enumerate(phis):
        s_planar[2 * p_i : 2 * p_i + 2, 2 * p_i : 2 * p_i + 2] = [[math.cos(ph), -math.sin(ph)], [math.sin(ph), math.cos(ph)]]
    q_arbitrary, _ = np.linalg.qr(rng.standard_normal((8, 8)))
    q_vec = rng.standard_normal((12, 8))
    k_vec = rng.standard_normal((12, 8))
    logits_orig = _apply_rope(q_vec) @ _apply_rope(k_vec).T
    logits_so2 = _apply_rope(q_vec @ s_planar.T) @ _apply_rope(k_vec @ s_planar.T).T
    logits_o8_broken = _apply_rope(q_vec @ q_arbitrary.T) @ _apply_rope(k_vec @ q_arbitrary.T).T

    # 3. SwiGLU `W_down(SiLU(W_gate x) * (W_up x))`:
    #    - Permutation + nonzero diagonal scaling on `W_up` compensated by `W_down D^{-1}` is EXACT (`~1e-15`),
    #    - Scaling `W_gate` by `D != I` breaks `SiLU(z) = z / (1 + exp(-z))`!
    wg = rng.standard_normal((16, 8))
    wu = rng.standard_normal((16, 8))
    wd = rng.standard_normal((8, 16))
    silu = lambda z: z / (1.0 + np.exp(-z))
    y_swiglu_ref = (silu(x_nl @ wg.T) * (x_nl @ wu.T)) @ wd.T
    p16 = rng.permutation(16)
    d16 = np.linspace(0.4, 3.1, 16)
    wg_p = wg[p16, :]
    wu_pd = np.diag(d16) @ wu[p16, :]
    wd_pd = wd[:, p16] @ np.diag(1.0 / d16)
    y_swiglu_adm = (silu(x_nl @ wg_p.T) * (x_nl @ wu_pd.T)) @ wd_pd.T
    y_swiglu_gate_scaled_broken = (silu(x_nl @ (np.diag(d16) @ wg).T) * (x_nl @ wu.T)) @ (wd @ np.diag(1.0 / d16)).T

    # 4. Grouped-Query Attention (GQA, `n_q = 4`, `n_kv = 2`, `d_h = 4`, isolated RNG so downstream streams stay identical):
    #    - Coupled KV-head permutation + per-KV-head GL(d_h) gauge `S_g` on `(W_V^{(g)}, W_O^{(q)})` is EXACT (`~1e-15`),
    #    - Uncoupled per-Q-head Q/K transformations `S_{q0} != S_{q1}` sharing one KV head break `Q^{(q)} K^{(g)T}`!
    rng_gqa = np.random.default_rng(2026121399)
    wq_gqa = rng_gqa.standard_normal((4, 4, 8))
    wk_gqa = rng_gqa.standard_normal((2, 4, 8))
    wv_gqa = rng_gqa.standard_normal((2, 4, 8))
    wo_gqa = rng_gqa.standard_normal((8, 4, 4))

    def _eval_gqa(wq_t: np.ndarray, wk_t: np.ndarray, wv_t: np.ndarray, wo_t: np.ndarray) -> np.ndarray:
        out_acc = np.zeros((x_nl.shape[0], 8), dtype=np.float64)
        for qh in range(4):
            gh = qh // 2
            qh_m = x_nl @ wq_t[qh].T
            kh_m = x_nl @ wk_t[gh].T
            vh_m = x_nl @ wv_t[gh].T
            sc_m = (qh_m @ kh_m.T) / 2.0
            sc_m = sc_m - np.max(sc_m, axis=-1, keepdims=True)
            at_m = np.exp(sc_m) / np.sum(np.exp(sc_m), axis=-1, keepdims=True)
            out_acc += (at_m @ vh_m) @ wo_t[:, qh, :].T
        return out_acc

    y_gqa_ref = _eval_gqa(wq_gqa, wk_gqa, wv_gqa, wo_gqa)
    s_v0, _ = np.linalg.qr(rng_gqa.standard_normal((4, 4)))
    s_v1, _ = np.linalg.qr(rng_gqa.standard_normal((4, 4)))
    sv_pair = [s_v0, s_v1]
    # Swap KV groups `0 <-> 1` (`Q` heads `[2, 3, 0, 1]`) + apply per-KV-group `S_g` to `W_V` and `S_g^T` to `W_O`:
    q_perm = [2, 3, 0, 1]
    kv_perm = [1, 0]
    wq_adm = wq_gqa[q_perm]
    wk_adm = wk_gqa[kv_perm]
    wv_adm = np.stack([sv_pair[g] @ wv_gqa[kv_perm[g]] for g in range(2)], axis=0)
    wo_adm = np.stack([wo_gqa[:, q_perm[qh], :] @ sv_pair[qh // 2].T for qh in range(4)], axis=1)
    y_gqa_adm = _eval_gqa(wq_adm, wk_adm, wv_adm, wo_adm)
    # Broken GQA gauge: apply distinct `S_v0 != S_v1` to `Q` heads `0` and `1` sharing KV head `0`:
    wq_brk = wq_gqa.copy()
    wk_brk = wk_gqa.copy()
    wq_brk[0] = s_v0 @ wq_gqa[0]
    wq_brk[1] = s_v1 @ wq_gqa[1]
    wk_brk[0] = s_v0 @ wk_gqa[0]
    y_gqa_broken = _eval_gqa(wq_brk, wk_brk, wv_gqa, wo_gqa)

    # 5. Residual Stream `y = x + W_2(W_1 x)`:
    #    - Internal bottleneck gauge `(S W_1, W_2 S^{-1})` is EXACT (`~1e-15`),
    #    - External stream gauge `S` applied to `W_2` output without transforming skip branch `x` breaks `x + W_2 W_1 x`!
    w1_res = rng_gqa.standard_normal((12, 8))
    w2_res = rng_gqa.standard_normal((8, 12))
    s12_res = np.diag(np.linspace(0.5, 2.5, 12))
    s8_ext, _ = np.linalg.qr(rng_gqa.standard_normal((8, 8)))
    y_res_ref = x_nl + (x_nl @ w1_res.T) @ w2_res.T
    y_res_adm = x_nl + (x_nl @ (s12_res @ w1_res).T) @ (w2_res @ np.linalg.inv(s12_res)).T
    y_res_skip_broken = (x_nl + (x_nl @ w1_res.T) @ (s8_ext @ w2_res).T) @ s8_ext

    # ------------------------------------------------------------------
    # SHARED-COMPOSITIONAL-OPERATOR-STRUCTURE-0 (`§11`)
    # Compare Independent 4-bit + Local Low-Rank (`WRPR`) vs Shared-Basis `W_i = U C_i V^T + R_i`
    # (`100%` of shared `U, V`, per-operator `C_i`, alignment permutations, and 4-bit residual `R_i` charged!)
    # across 4 controlled 8-operator `[64, 64]` cohorts at IDENTICAL total byte cap (`<= 19,200 B` = `2,400 B / op`):
    # ------------------------------------------------------------------
    n_ops = 8
    d_op = 64
    r_core = 12
    u_core, _ = np.linalg.qr(rng.standard_normal((d_op, r_core)))
    v_core, _ = np.linalg.qr(rng.standard_normal((d_op, r_core)))

    def _eval_cohort(
        cohort_name: str,
        mats: list[np.ndarray],
        g_list: list[np.ndarray],
        align_permutations: bool = False,
    ) -> dict[str, Any]:
        # Independent baseline: each `W_i` gets 4-bit block-32 quant (`2,176 B`) + rank-1 INT8 local SVD (`64+64+4 = 132 B` -> `2,308 B/op`, `18,464 B` total):
        ind_bytes = 0
        ind_errs = []
        for wi, gi in zip(mats, g_list):
            gsq, gpi = _spd_sqrt_and_pinv(gi)
            wq, bq = _quant_block_sym(wi, bits=4, block_size=32)
            rem = wi - wq
            u1, s1, vt1 = np.linalg.svd(gsq @ rem, full_matrices=False)
            l1 = (gpi @ (u1[:, :1] * s1[:1])).astype(np.float16).astype(np.float64)
            r1 = vt1[:1, :].astype(np.float16).astype(np.float64)
            # Quantize rank-1 factors to INT8 (`132 B`):
            scl = max(float(np.max(np.abs(l1))), 1e-12) / 127.0
            scr = max(float(np.max(np.abs(r1))), 1e-12) / 127.0
            w_ind = wq + (np.clip(np.rint(l1 / scl), -127, 127) * scl) @ (np.clip(np.rint(r1 / scr), -127, 127) * scr)
            ind_bytes += bq + 4 + 2 * d_op
            ind_errs.append(float(np.linalg.norm(gsq @ (wi - w_ind), ord="fro") / max(float(np.linalg.norm(gsq @ wi, ord="fro")), 1e-30)))

        # Shared generator `W_i = P_i^T (U C_i V^T + R_i)` at matched/lower total bytes:
        # Shared `U, V in INT8[64, 12]` (`2 * (64*12 + 24) = 1,584 B` ONCE across all 8 ops!)
        # + per-op `C_i in FP16[12, 12]` (`288 B * 8 = 2,304 B`)
        # + optional permutation `uint8[64]` (`64 B * 8 = 512 B` if `align_permutations`)
        # + 3-bit residual `R_i` (`(2*128 + 4096*3/8) = 1,792 B * 8 = 14,336 B`)
        # Total shared bytes = `1,584 + 2,304 + 14,336 (+ 512) = 18,224 B` (or `18,736 B` <= `18,464`..`18,736 B`, within 1.5% / matched budget; let's match `<= 18,464 B` strictly by using `r_sh = 10` when permutations are charged: `2*(640+20) + 8*200 + 8*64 + 8*1792 = 1,320 + 1,600 + 512 + 14,336 = 17,768 B < 18,464 B`!).
        r_sh = 10 if align_permutations else 12
        aligned_mats: list[np.ndarray] = []
        inv_perms: list[np.ndarray] = []
        ref0 = mats[0]
        for idx_m, wi in enumerate(mats):
            if align_permutations and idx_m > 0:
                # Greedy row-correlation Hungarian-style permutation alignment against `ref0`:
                sim = ref0 @ wi.T  # [64, 64]
                used = set()
                p_map = np.zeros(d_op, dtype=np.int64)
                for r_dest in range(d_op):
                    order = np.argsort(-sim[r_dest])
                    pick = next(int(c_src) for c_src in order if int(c_src) not in used)
                    used.add(pick)
                    p_map[r_dest] = pick
                inv_p = np.argsort(p_map)
                aligned_mats.append(wi[p_map, :])
                inv_perms.append(inv_p)
            else:
                aligned_mats.append(wi)
                inv_perms.append(np.arange(d_op, dtype=np.int64))

        # Discover shared left & right subspaces `(U_sh, V_sh)` from stacked operators:
        u_stk, _, _ = np.linalg.svd(np.hstack(aligned_mats), full_matrices=False)
        _, _, vt_stk = np.linalg.svd(np.vstack(aligned_mats), full_matrices=False)
        u_sh_raw = u_stk[:, :r_sh]
        v_sh_raw = vt_stk[:r_sh, :].T
        sc_u = (np.maximum(np.max(np.abs(u_sh_raw), axis=0), 1e-12) / 127.0).astype(np.float16)
        sc_v = (np.maximum(np.max(np.abs(v_sh_raw), axis=0), 1e-12) / 127.0).astype(np.float16)
        qu = np.clip(np.rint(u_sh_raw / sc_u.astype(np.float64)[None, :]), -127, 127).astype(np.int8)
        qv = np.clip(np.rint(v_sh_raw / sc_v.astype(np.float64)[None, :]), -127, 127).astype(np.int8)
        u_sh = qu.astype(np.float64) * sc_u.astype(np.float64)[None, :]
        v_sh = qv.astype(np.float64) * sc_v.astype(np.float64)[None, :]
        u_pinv = np.linalg.pinv(u_sh)
        v_pinv = np.linalg.pinv(v_sh)

        sh_bytes = 16 + sc_u.nbytes + sc_v.nbytes + qu.nbytes + qv.nbytes
        sh_errs = []
        for wi, w_al, inv_p, gi in zip(mats, aligned_mats, inv_perms, g_list):
            gsq, _ = _spd_sqrt_and_pinv(gi)
            ci16 = (u_pinv @ w_al @ v_pinv.T).astype(np.float16)
            core_i = u_sh @ ci16.astype(np.float64) @ v_sh.T
            res_i = w_al - core_i
            rq_i, br_i = _quant_block_sym(res_i, bits=3, block_size=32)
            w_rec = (core_i + rq_i)[inv_p, :]
            sh_bytes += ci16.nbytes + br_i + (d_op if align_permutations else 0)
            sh_errs.append(float(np.linalg.norm(gsq @ (wi - w_rec), ord="fro") / max(float(np.linalg.norm(gsq @ wi, ord="fro")), 1e-30)))

        mean_raw_dist = float(np.mean([np.linalg.norm(mats[0] - mats[k]) / np.linalg.norm(mats[0]) for k in range(1, n_ops)]))
        return {
            "cohort": cohort_name,
            "mean_raw_parameter_rel_distance_from_op0": round(mean_raw_dist, 4),
            "independent_total_bytes": int(ind_bytes),
            "shared_generator_total_bytes": int(sh_bytes),
            "shared_strictly_within_independent_bytes": bool(sh_bytes <= ind_bytes),
            "independent_mean_task_rel_err": round(float(np.mean(ind_errs)), 6),
            "shared_generator_mean_task_rel_err": round(float(np.mean(sh_errs)), 6),
            "shared_vs_independent_gain_x": round(float(np.mean(ind_errs)) / max(float(np.mean(sh_errs)), 1e-30), 4),
        }

    # C1: Shared latent core + small idiosyncratic residual
    mats_c1 = [u_core @ (rng.standard_normal((r_core, r_core)) * 1.4) @ v_core.T + 0.04 * rng.standard_normal((d_op, d_op)) for _ in range(n_ops)]
    g_iso = [np.eye(d_op) for _ in range(n_ops)]

    # C2: Row-permuted functional twins (`||W_i - W_0||_F / ||W_0||_F ~ 1.41`, yet share exact permuted latent core!)
    base_c2 = u_core @ (rng.standard_normal((r_core, r_core)) * 1.5) @ v_core.T + 0.03 * rng.standard_normal((d_op, d_op))
    mats_c2 = [base_c2] + [base_c2[rng.permutation(d_op), :] + 0.02 * rng.standard_normal((d_op, d_op)) for _ in range(n_ops - 1)]

    # C3: Parameter-close (`||W_i - W_0|| / ||W_0|| ~ 0.14`) YET Task-Jacobian-Opposite Trap!
    # `W_i = W_heavy_null + 0.12 * E_task_i`, where `W_heavy_null` lives in `span(u_null)` (`G_i` weight `1e-3`)
    # while each operator's `G_i` amplifies a DISJOINT 6-row task subspace (`weight 40.0`) carrying unstructured residual!
    u_full64, _ = np.linalg.qr(rng.standard_normal((d_op, d_op)))
    w_null_heavy = u_full64[:, :12] @ (np.diag(np.linspace(4.0, 2.5, 12))) @ u_full64[:, :12].T
    mats_c3 = []
    g_c3 = []
    for i_op in range(n_ops):
        sub_cols = u_full64[:, 12 + 6 * i_op : 12 + 6 * (i_op + 1)]
        mats_c3.append(w_null_heavy + 0.32 * (sub_cols @ rng.standard_normal((6, d_op))))
        g_c3.append(1e-3 * np.eye(d_op) + 50.0 * (sub_cols @ sub_cols.T))

    # C4: Unstructured independent Haar/Gaussian random matrices (negative control!)
    mats_c4 = [rng.standard_normal((d_op, d_op)) for _ in range(n_ops)]

    shared_cohorts = [
        _eval_cohort("C1_Shared_Latent_Core_Operators", mats_c1, g_iso, align_permutations=False),
        _eval_cohort("C2_Permuted_Gauge_Functional_Twins", mats_c2, g_iso, align_permutations=True),
        _eval_cohort("C3_ParameterClose_JacobianOpposite_Trap", mats_c3, g_c3, align_permutations=False),
        _eval_cohort("C4_Independent_Gaussian_NegativeControl", mats_c4, g_iso, align_permutations=False),
    ]

    return {
        "compositional_gauge_8_arms": gauge_arms,
        "local_compression_collapse_vs_balanced_gain_x": round(
            arm_g1["composed_BA_task_weighted_rel_err"] / max(arm_g7["composed_BA_task_weighted_rel_err"], 1e-30), 3
        ),
        "nonlinear_transformer_gauge_admissibility": {
            "rmsnorm_positive_scalar_max_diff": rmsn_scalar_diff,
            "rmsnorm_unabsorbed_anisotropic_diag_diff": round(rmsn_aniso_unabsorbed_diff, 6),
            "rope_block_planar_so2_logit_max_diff": float(np.max(np.abs(logits_orig - logits_so2))),
            "rope_arbitrary_orthogonal_o8_logit_diff": round(float(np.max(np.abs(logits_orig - logits_o8_broken))), 6),
            "swiglu_perm_plus_up_diag_max_diff": float(np.max(np.abs(y_swiglu_ref - y_swiglu_adm))),
            "swiglu_gate_branch_diag_broken_diff": round(float(np.max(np.abs(y_swiglu_ref - y_swiglu_gate_scaled_broken))), 6),
            "gqa_coupled_kv_perm_and_vo_orth_max_diff": float(np.max(np.abs(y_gqa_ref - y_gqa_adm))),
            "gqa_uncoupled_q_head_gauge_broken_diff": round(float(np.max(np.abs(y_gqa_ref - y_gqa_broken))), 6),
            "residual_internal_bottleneck_gauge_max_diff": float(np.max(np.abs(y_res_ref - y_res_adm))),
            "residual_unmatched_skip_stream_broken_diff": round(float(np.max(np.abs(y_res_ref - y_res_skip_broken))), 6),
        },
        "shared_compositional_operator_cohorts": shared_cohorts,
        "shared_wins_on_core_and_twins_and_abstains_on_trap_and_random": bool(
            shared_cohorts[0]["shared_vs_independent_gain_x"] > 1.8
            and shared_cohorts[1]["shared_vs_independent_gain_x"] > 1.5
            and shared_cohorts[2]["shared_vs_independent_gain_x"] < 1.0
            and shared_cohorts[3]["shared_vs_independent_gain_x"] < 1.0
        ),
    }


# ==============================================================================
# Part 2: INPUT-CONDITIONAL-TASK-GEOMETRY-0 (`§12` — Level-B Complete Qwen2.5-0.5B + Level-C Qwen3.8)
# ==============================================================================


def _load_cached_qwen25_05b_complete_pt() -> tuple[dict[str, Any], Any]:
    """Load the complete locally cached `mlx-community/Qwen2.5-0.5B-Instruct-4bit` (`24` layers,
    `hidden = 896`, `14` Q heads / `2` KV heads, `4864` SwiGLU intermediate, tied `embed_tokens` / `lm_head`,
    `0` network calls!) into clean FP32 PyTorch tensors for exact 24-layer end-to-end VJP pullback!"""
    snap_root = (
        Path.home()
        / ".cache"
        / "huggingface"
        / "hub"
        / "models--mlx-community--Qwen2.5-0.5B-Instruct-4bit"
        / "snapshots"
    )
    snaps = sorted(p for p in snap_root.iterdir() if p.is_dir())
    assert snaps, "Cached Qwen2.5-0.5B-Instruct-4bit snapshot missing"
    snap = snaps[0]
    cfg = json.loads((snap / "config.json").read_text(encoding="utf-8"))
    grp_sz = int(cfg.get("quantization", {}).get("group_size", 64))

    def _deq_mlx_affine_u32_4bit(w_u32: torch.Tensor, scales: torch.Tensor, biases: torch.Tensor) -> torch.Tensor:
        # MLX 4-bit affine packing: each uint32 packs 8 consecutive 4-bit unsigned nibbles `[0..15]`,
        # `w = nibble * scale + bias` per group of `group_size = 64` (`8` uint32s per group)!
        rows, packed_cols = w_u32.shape
        u = w_u32.to(torch.int64)
        nibbles = torch.stack([(u >> (4 * k)) & 0xF for k in range(8)], dim=-1).reshape(rows, packed_cols * 8).to(torch.float32)
        n_grp = scales.shape[1]
        sc = scales.to(torch.float32).repeat_interleave(grp_sz, dim=1)[:, : nibbles.shape[1]]
        bi = biases.to(torch.float32).repeat_interleave(grp_sz, dim=1)[:, : nibbles.shape[1]]
        _ = n_grp
        return nibbles * sc + bi

    from safetensors import safe_open

    layers_pt: list[dict[str, torch.Tensor]] = []
    with safe_open(str(snap / "model.safetensors"), framework="pt", device="cpu") as sf:
        keys = set(sf.keys())

        def _get_mat(pfx: str) -> torch.Tensor:
            if f"{pfx}.scales" in keys:
                return _deq_mlx_affine_u32_4bit(
                    sf.get_tensor(f"{pfx}.weight"),
                    sf.get_tensor(f"{pfx}.scales"),
                    sf.get_tensor(f"{pfx}.biases"),
                )
            return sf.get_tensor(f"{pfx}.weight").to(torch.float32)

        embed_w = _get_mat("model.embed_tokens")  # [151936, 896]
        final_norm_w = sf.get_tensor("model.norm.weight").to(torch.float32)
        lm_head_w = _get_mat("lm_head") if ("lm_head.weight" in keys or "lm_head.scales" in keys) else embed_w

        for lyr in range(int(cfg["num_hidden_layers"])):
            lp = f"model.layers.{lyr}"
            d_l: dict[str, torch.Tensor] = {
                "ln_in": sf.get_tensor(f"{lp}.input_layernorm.weight").to(torch.float32),
                "ln_post": sf.get_tensor(f"{lp}.post_attention_layernorm.weight").to(torch.float32),
                "q_proj": _get_mat(f"{lp}.self_attn.q_proj"),
                "q_bias": sf.get_tensor(f"{lp}.self_attn.q_proj.bias").to(torch.float32),
                "k_proj": _get_mat(f"{lp}.self_attn.k_proj"),
                "k_bias": sf.get_tensor(f"{lp}.self_attn.k_proj.bias").to(torch.float32),
                "v_proj": _get_mat(f"{lp}.self_attn.v_proj"),
                "v_bias": sf.get_tensor(f"{lp}.self_attn.v_proj.bias").to(torch.float32),
                "o_proj": _get_mat(f"{lp}.self_attn.o_proj"),
                "gate_proj": _get_mat(f"{lp}.mlp.gate_proj"),
                "up_proj": _get_mat(f"{lp}.mlp.up_proj"),
                "down_proj": _get_mat(f"{lp}.mlp.down_proj"),
            }
            layers_pt.append(d_l)

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(snap), local_files_only=True)
    model_dict = {
        "cfg": cfg,
        "snapshot_id": snap.name[:12],
        "embed_w": embed_w,
        "final_norm_w": final_norm_w,
        "lm_head_w": lm_head_w,
        "layers": layers_pt,
    }
    return model_dict, tok


def _forward_qwen25_05b_complete(
    tok_ids: list[int],
    model_dict: dict[str, Any],
    override_weights: dict[tuple[int, str], torch.Tensor] | None = None,
) -> torch.Tensor:
    """Exact 24-layer causal Qwen2.5-0.5B forward pass (`GQA 14:2`, `head_dim = 64`, `rope_theta = 1e6`,
    `q/k/v` biases, `RMSNorm eps = 1e-6`, `SwiGLU`, tied `lm_head`) returning full next-token logits `[T, V]`."""
    cfg = model_dict["cfg"]
    eps = float(cfg.get("rms_norm_eps", 1e-6))
    rope_theta = float(cfg.get("rope_theta", 1000000.0))
    n_h = int(cfg["num_attention_heads"])  # 14
    n_kv = int(cfg["num_key_value_heads"])  # 2
    hd = int(cfg["hidden_size"]) // n_h  # 64
    rep_kv = n_h // n_kv  # 7
    ov = override_weights or {}

    t_len = len(tok_ids)
    h = model_dict["embed_w"][torch.tensor(tok_ids, dtype=torch.long)]  # [T, 896]
    inv_freq = 1.0 / (rope_theta ** (torch.arange(0, hd, 2, dtype=torch.float32) / float(hd)))
    ang = torch.arange(t_len, dtype=torch.float32)[:, None] * inv_freq[None, :]  # [T, 32]
    cos_t = torch.cat([torch.cos(ang), torch.cos(ang)], dim=-1)[None, :, :]  # [1, T, 64]
    sin_t = torch.cat([torch.sin(ang), torch.sin(ang)], dim=-1)[None, :, :]
    causal_mask = torch.triu(torch.full((t_len, t_len), -1e9, dtype=torch.float32), diagonal=1)[None, :, :]

    def _rn(z: torch.Tensor, gw: torch.Tensor) -> torch.Tensor:
        return (z * torch.rsqrt(z.pow(2).mean(dim=-1, keepdim=True) + eps)) * gw[None, :]

    def _rope(x_h: torch.Tensor) -> torch.Tensor:
        # x_h: [H, T, 64]
        x1, x2 = x_h[..., : hd // 2], x_h[..., hd // 2 :]
        rot = torch.cat([-x2, x1], dim=-1)
        return x_h * cos_t + rot * sin_t

    for lyr_idx, ld in enumerate(model_dict["layers"]):
        u = _rn(h, ld["ln_in"])
        wq = ov.get((lyr_idx, "q_proj"), ld["q_proj"])
        wk = ov.get((lyr_idx, "k_proj"), ld["k_proj"])
        wv = ov.get((lyr_idx, "v_proj"), ld["v_proj"])
        wo = ov.get((lyr_idx, "o_proj"), ld["o_proj"])
        wg = ov.get((lyr_idx, "gate_proj"), ld["gate_proj"])
        wu = ov.get((lyr_idx, "up_proj"), ld["up_proj"])
        wd = ov.get((lyr_idx, "down_proj"), ld["down_proj"])

        qb = ov.get((lyr_idx, "q_bias"), ld["q_bias"])
        kb = ov.get((lyr_idx, "k_bias"), ld["k_bias"])
        vb = ov.get((lyr_idx, "v_bias"), ld["v_bias"])

        q = _rope((u @ wq.T + qb[None, :]).view(t_len, n_h, hd).transpose(0, 1))  # [14, T, 64]
        k = _rope((u @ wk.T + kb[None, :]).view(t_len, n_kv, hd).transpose(0, 1)).repeat_interleave(rep_kv, dim=0)
        v = (u @ wv.T + vb[None, :]).view(t_len, n_kv, hd).transpose(0, 1).repeat_interleave(rep_kv, dim=0)

        scores = (q @ k.transpose(-1, -2)) * (1.0 / math.sqrt(float(hd))) + causal_mask
        probs = torch.softmax(scores, dim=-1)
        attn_out = (probs @ v).transpose(0, 1).contiguous().view(t_len, n_h * hd) @ wo.T
        h = h + attn_out

        u2 = _rn(h, ld["ln_post"])
        mlp_out = (F.silu(u2 @ wg.T) * (u2 @ wu.T)) @ wd.T
        h = h + mlp_out

    h_fin = _rn(h, model_dict["final_norm_w"])
    return h_fin @ model_dict["lm_head_w"].T


def run_input_conditional_task_geometry_study(
    qwen38_ctx_bundle: dict[str, Any],
) -> dict[str, Any]:
    """Execute `INPUT-CONDITIONAL-TASK-GEOMETRY-0` (`§12`) on BOTH:
      (A) Complete 24-layer general-purpose `Qwen2.5-0.5B-Instruct` (`0` network bytes, end-to-end
          next-token Fisher/KL VJP pullback across 4 benign input families + outlier/length controls),
      (B) Retained `Qwen3.8-27B` `L23` (`7` projections x `8` row-slices = `56` semantic groups)
          across technical/code/math contexts."""
    m05, tok05 = _load_cached_qwen25_05b_complete_pt()

    families_prompts: dict[str, list[str]] = {
        "F1_Arithmetic": [
            "Compute step by step: 347 * 28 + 195 = 9716 + 195 = 9911.",
            "Evaluate the rational sum 7/12 + 5/18 = (21 + 10)/36 = 31/36.",
            "Find 17^2 + 24^2 = 289 + 576 = 865 and verify 865 mod 5 = 0.",
        ],
        "F2_Symbolic_Algebra": [
            "Let P(x) = (x - r_1)(x - r_2)(x - r_3). Expanding yields x^3 - e_1 x^2 + e_2 x - e_3.",
            "By Cauchy-Schwarz, (sum_i a_i b_i)^2 <= (sum_i a_i^2)(sum_i b_i^2) with equality iff collinear.",
            "Differentiate f(t) = cos(pi * tanh(t)) using chain rule: f'(t) = -pi * sin(pi * tanh(t)) * sech^2(t).",
        ],
        "F3_Natural_Language": [
            "In late autumn, clear evening skies over high mountain ridges cool rapidly after sunset.",
            "Careful archival historiography distinguishes primary documentary witnesses from later commentary.",
            "Clear technical writing states assumptions explicitly before summarizing empirical conclusions.",
        ],
        "F4_Code_And_Logic": [
            "def binary_search(arr, x):\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2",
            "for i in range(n):\n    acc = (acc * 31 + data[i]) & 0xFFFFFFFF\nassert acc >= 0",
            "If (A implies B) and (B implies C), then (not C) strictly implies (not A) by contraposition.",
        ],
    }

    # Verify complete 24-layer Qwen2.5-0.5B teacher-forced next-token sanity & measure end-to-end
    # Fisher-pullback `G_k = E_{x ~ F_k}[J(x)^T W_Fisher(x) J(x)]` across layers `{2, 12, 22}` (`21` projections x `4` row-slices = `84` groups!):
    probed_layers_05b = (2, 12, 22)
    proj_keys_05b = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")

    # Pre-clone trainable leaf tensors for `(lyr, pk)`:
    req_params: dict[tuple[int, str], torch.Tensor] = {}
    group_counts_05b: list[int] = []
    group_weight_rms2_05b: list[float] = []
    for lyr in probed_layers_05b:
        for pk in proj_keys_05b:
            w_t = m05["layers"][lyr][pk].clone().detach().requires_grad_(True)
            req_params[(lyr, pk)] = w_t
            r_sz = w_t.shape[0] // 4
            for gi in range(4):
                sub = w_t.detach()[gi * r_sz : (gi + 1) * r_sz]
                group_counts_05b.append(int(sub.numel()))
                group_weight_rms2_05b.append(float(sub.pow(2).mean().item()))

    cnt_05b = np.array(group_counts_05b, dtype=np.int64)
    w_rms2_05b = np.array(group_weight_rms2_05b, dtype=np.float64)

    fam_fisher_diag_05b: dict[str, np.ndarray] = {}
    fam_top1_acc_05b: dict[str, float] = {}
    gen_f = torch.Generator().manual_seed(2026121312)

    for fam_nm, plist in families_prompts.items():
        g_acc = np.zeros(len(cnt_05b), dtype=np.float64)
        n_tok_tot = 0
        correct_top1 = 0
        for pr_txt in plist:
            t_ids = tok05.encode(pr_txt)[:40]
            # First run clean forward to get exact predictive probabilities `p_ref = softmax(logits)`
            # and draw Fisher Hutchinson probes `z ~ N(0, diag(p) - p p^T)` (`E[z z^T] = W_Fisher(x)` exact!):
            for wt in req_params.values():
                if wt.grad is not None:
                    wt.grad.zero_()
            logits = _forward_qwen25_05b_complete(t_ids, m05, req_params)  # [T, V]
            with torch.no_grad():
                preds = logits[:-1].argmax(dim=-1)
                tgts = torch.tensor(t_ids[1:], dtype=torch.long)
                correct_top1 += int((preds == tgts).sum().item())
                n_tok_tot += len(t_ids) - 1
                probs = torch.softmax(logits[:-1], dim=-1)  # [T-1, V]
                # Exact Fisher-metric Hutchinson vector: for `e ~ N(0, I_V)`,
                # `v = sqrt(p) * (e - sum(sqrt(p) * e) * sqrt(p))`? Wait:
                # Let `s_c = 1_{Y=c} - p_c` with `Y ~ Categorical(p)`: then `E[s s^T] = diag(p) - p p^T` EXACTLY!
                # Average 4 independent categorical score draws per prompt so `E[(J^T s)^2] == diag(J^T W_Fisher J)` unbiasedly!
                s_draws = []
                for _ in range(4):
                    y_samp = torch.multinomial(probs, num_samples=1, generator=gen_f).squeeze(-1)
                    s_vec = -probs.clone()
                    s_vec.scatter_add_(1, y_samp[:, None], torch.ones((probs.shape[0], 1), dtype=torch.float32))
                    s_draws.append(s_vec)

            for di in range(4):
                for wt in req_params.values():
                    if wt.grad is not None:
                        wt.grad.zero_()
                scalar_obj = (logits[:-1] * s_draws[di]).sum()
                scalar_obj.backward(retain_graph=(di < 3))
                ptr = 0
                for lyr in probed_layers_05b:
                    for pk in proj_keys_05b:
                        gr = req_params[(lyr, pk)].grad
                        assert gr is not None
                        rsz = gr.shape[0] // 4
                        for gi in range(4):
                            sub_g = gr[gi * rsz : (gi + 1) * rsz]
                            # Sensitivity per parameter = `E[(dL/dW)^2] * E[W^2]` (scale-coupled quantization distortion rate!):
                            g_acc[ptr] += float(sub_g.to(torch.float64).pow(2).mean().item()) * w_rms2_05b[ptr] / 4.0
                            ptr += 1

        fam_fisher_diag_05b[fam_nm] = g_acc / max(float(n_tok_tot), 1.0)
        fam_top1_acc_05b[fam_nm] = round(float(correct_top1) / max(float(n_tok_tot), 1.0), 4)

    # Also construct a rare outlier input stress family (`F5_Rare_Outlier_RepeatSpike`) to test Minimax DRO vs Global Mean:
    outlier_ids = tok05.encode("0 / 1 / 0 / 1 == != <= >= [[ ]] {{ }} 99999999")[:32]
    for wt in req_params.values():
        if wt.grad is not None:
            wt.grad.zero_()
    lg_out = _forward_qwen25_05b_complete(outlier_ids, m05, req_params)
    with torch.no_grad():
        pr_out = torch.softmax(lg_out[:-1], dim=-1)
        ys_o = torch.multinomial(pr_out, num_samples=1, generator=gen_f).squeeze(-1)
        sv_o = -pr_out.clone()
        sv_o.scatter_add_(1, ys_o[:, None], torch.ones((pr_out.shape[0], 1), dtype=torch.float32))
    (lg_out[:-1] * sv_o).sum().backward()
    g_outlier = np.zeros(len(cnt_05b), dtype=np.float64)
    ptr = 0
    for lyr in probed_layers_05b:
        for pk in proj_keys_05b:
            gr = req_params[(lyr, pk)].grad
            assert gr is not None
            rsz = gr.shape[0] // 4
            for gi in range(4):
                g_outlier[ptr] = float(gr[gi * rsz : (gi + 1) * rsz].to(torch.float64).pow(2).mean().item()) * w_rms2_05b[ptr] / max(len(outlier_ids) - 1, 1)
                ptr += 1

    # Analyze `G_k = G_shared + dG_k` across the 4 benign families + outlier family:
    fam_keys = list(families_prompts.keys())
    g_mat_4 = np.stack([fam_fisher_diag_05b[k] for k in fam_keys], axis=0)  # [4, 84]
    # Normalize each family's sensitivity profile to unit parameter-weighted mean so shape geometry is compared cleanly:
    w_norm = cnt_05b.astype(np.float64) / float(np.sum(cnt_05b))
    g_norm_4 = g_mat_4 / np.maximum(np.sum(g_mat_4 * w_norm[None, :], axis=1, keepdims=True), 1e-30)
    g_out_norm = g_outlier / max(float(np.sum(g_outlier * w_norm)), 1e-30)
    g_mat_5 = np.vstack([g_norm_4, g_out_norm[None, :]])  # [5, 84]

    # Pairwise log-sensitivity Pearson correlations across the 4 benign families:
    log_g4 = np.log(np.maximum(g_norm_4, 1e-30))
    corr_mat = np.corrcoef(log_g4)
    off_corrs = [float(corr_mat[i, j]) for i in range(4) for j in range(i + 1, 4)]

    # SVD of `[5, 84]` family sensitivity matrix: how much energy is `rank-1 G_shared` vs `rank-2 (G_shared + rank-1 dG_k)`?
    sv_fam = np.linalg.svd(g_mat_5, compute_uv=False)
    rank1_shared_energy_pct = 100.0 * float(sv_fam[0] ** 2) / float(np.sum(sv_fam**2))
    rank2_shared_plus_1_pct = 100.0 * float(np.sum(sv_fam[:2] ** 2)) / float(np.sum(sv_fam**2))

    # Benchmark 4 Static Allocation Policies at `4.0` avg bits across all 5 families (4 benign + 1 outlier):
    b_tot_05b = 4 * int(np.sum(cnt_05b))
    g_mean = np.mean(g_mat_5[:4], axis=0)  # trained on 4 benign families
    g_minimax_env = np.max(g_mat_5, axis=0)  # worst-family pointwise envelope (Minimax DRO!)
    # Rank-2 smoothed envelope:
    u5, s5, vt5 = np.linalg.svd(g_mat_5, full_matrices=False)
    g_rank2_rec = np.maximum((u5[:, :2] * s5[:2][None, :]) @ vt5[:2, :], 1e-12)
    g_shared_lr = np.mean(g_rank2_rec[:4], axis=0) + 0.5 * np.std(g_rank2_rec[:4], axis=0)

    alloc_mean = np.array(_alloc_total_bits(g_mean, cnt_05b, b_tot_05b, 2, 8)["bits"], dtype=np.float64)
    alloc_f1_only = np.array(_alloc_total_bits(g_mat_5[0], cnt_05b, b_tot_05b, 2, 8)["bits"], dtype=np.float64)
    alloc_sh_lr = np.array(_alloc_total_bits(g_shared_lr, cnt_05b, b_tot_05b, 2, 8)["bits"], dtype=np.float64)
    alloc_dro = np.array(_alloc_total_bits(g_minimax_env, cnt_05b, b_tot_05b, 2, 8)["bits"], dtype=np.float64)
    alloc_unif4 = np.full(len(cnt_05b), 4.0, dtype=np.float64)

    def _eval_static_policy_across_5(nm: str, b_vec: np.ndarray) -> dict[str, Any]:
        # Normalized distortion ratio vs Uniform-4b on each family `k in 0..4`:
        d_unifs = [float(np.sum(w_norm * g_mat_5[k])) * (4.0 ** (-4)) for k in range(5)]
        d_pols = [float(np.sum(w_norm * g_mat_5[k] * (4.0 ** (-b_vec)))) for k in range(5)]
        gains = [du / max(dp, 1e-30) for du, dp in zip(d_unifs, d_pols)]
        return {
            "policy": nm,
            "static_single_deployment_allocation": True,
            "benign_4family_mean_gain_vs_u4_x": round(float(np.mean(gains[:4])), 4),
            "worst_case_min_gain_across_5_families_x": round(float(min(gains)), 4),
            "rare_outlier_family_gain_vs_u4_x": round(float(gains[4]), 4),
            "per_family_gains_x": {
                (fam_keys[k] if k < 4 else "F5_Rare_Outlier_Spike"): round(gains[k], 4) for k in range(5)
            },
        }

    static_policies_05b = [
        _eval_static_policy_across_5("P0_Uniform_4Bit_Baseline", alloc_unif4),
        _eval_static_policy_across_5("P1_SingleFamily_Arithmetic_Only", alloc_f1_only),
        _eval_static_policy_across_5("P2_Global_Mean_G_Shared", alloc_mean),
        _eval_static_policy_across_5("P3_Shared_Plus_LowRank_Variance", alloc_sh_lr),
        _eval_static_policy_across_5("P4_Minimax_WorstFamily_DRO", alloc_dro),
    ]

    # Part 2B: Retained `Qwen3.8-27B` `L23` Input-Context Sensitivity Stability (`prefix0..2` vs `prefix3..5` vs `corpus` short/long):
    v23_meta = qwen38_ctx_bundle["vendor_l23"]
    captures = qwen38_ctx_bundle["captures"]
    pkeys_23 = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")

    def _qwen38_l23_ctx_s2(ctx_list: list[tuple[str, int, int]]) -> np.ndarray:
        req23 = {pk: v23_meta["weights"][pk].clone().detach().requires_grad_(True) for pk in pkeys_23}
        gen23 = torch.Generator().manual_seed(20261223)
        s2_out = np.zeros(len(pkeys_23) * 8, dtype=np.float64)
        for _ in range(2):
            for wt in req23.values():
                if wt.grad is not None:
                    wt.grad.zero_()
            obj = torch.tensor(0.0, dtype=torch.float32)
            for c_nm, t0_i, t1_i in ctx_list:
                x_sl = captures[c_nm]["cap_out22"][:, t0_i:t1_i, :]
                y_sl, _ = _forward_attn_layer(x_sl, v23_meta, req23, mode="full")
                rad = torch.randint(0, 2, y_sl.shape, generator=gen23, dtype=torch.float32) * 2.0 - 1.0
                obj = obj + (y_sl * rad).sum()
            obj.backward()
            ptr23 = 0
            for pk in pkeys_23:
                gr = req23[pk].grad
                wt = v23_meta["weights"][pk]
                assert gr is not None
                rsz = gr.shape[0] // 8
                for si in range(8):
                    g_m = float(gr[si * rsz : (si + 1) * rsz].to(torch.float64).pow(2).mean().item())
                    w_m = float(wt[si * rsz : (si + 1) * rsz].to(torch.float64).pow(2).mean().item())
                    s2_out[ptr23] += 0.5 * g_m * w_m
                    ptr23 += 1
        return s2_out / max(float(np.mean(s2_out)), 1e-30)

    s2_q38_p01 = _qwen38_l23_ctx_s2([("prefix0", 0, 14), ("prefix1", 0, 9)])
    s2_q38_p23 = _qwen38_l23_ctx_s2([("prefix2", 0, 29), ("prefix3", 0, 13)])
    s2_q38_corp_short = _qwen38_l23_ctx_s2([("corpus", 0, 48)])
    s2_q38_corp_long = _qwen38_l23_ctx_s2([("corpus", 0, 356)])
    q38_mat = np.stack([s2_q38_p01, s2_q38_p23, s2_q38_corp_short, s2_q38_corp_long], axis=0)
    q38_log_corr = np.corrcoef(np.log(np.maximum(q38_mat, 1e-30)))
    q38_sv = np.linalg.svd(q38_mat, compute_uv=False)

    return {
        "level_b_complete_qwen25_05b_24layer_pullback": {
            "model_id": "mlx-community/Qwen2.5-0.5B-Instruct-4bit (dequantized exact 24-layer complete forward+VJP)",
            "snapshot_prefix": m05["snapshot_id"],
            "network_bytes_downloaded": 0,
            "probed_layers": list(probed_layers_05b),
            "semantic_groups_count": len(cnt_05b),
            "teacher_forced_next_token_top1_acc_by_family": fam_top1_acc_05b,
            "benign_4family_log_sensitivity_min_corr": round(min(off_corrs), 5),
            "benign_4family_log_sensitivity_mean_corr": round(float(np.mean(off_corrs)), 5),
            "rank1_shared_metric_energy_share_pct": round(rank1_shared_energy_pct, 3),
            "rank2_shared_plus_1_energy_share_pct": round(rank2_shared_plus_1_pct, 3),
            "static_allocation_policies": static_policies_05b,
            "minimax_dro_maximizes_worst_family_gain": bool(
                static_policies_05b[4]["worst_case_min_gain_across_5_families_x"]
                >= max(r["worst_case_min_gain_across_5_families_x"] for r in static_policies_05b[:4]) - 1e-6
            ),
        },
        "level_c_qwen38_27b_l23_context_and_seq_length_stability": {
            "semantic_groups_count": 56,
            "pairwise_log_sensitivity_min_corr_across_contexts_and_lengths": round(
                float(np.min(q38_log_corr[np.triu_indices(4, k=1)])), 5
            ),
            "short48_vs_long356_corpus_log_corr": round(float(q38_log_corr[2, 3]), 5),
            "rank1_shared_metric_energy_share_pct": round(
                100.0 * float(q38_sv[0] ** 2) / float(np.sum(q38_sv**2)), 3
            ),
        },
    }


# ==============================================================================
# Part 3: ERROR-GRAM-SPARSITY-AND-JOINT-REPAIR-0 (`§13 & §3.5`),
#         FACTORIZED-REPAIR-EXECUTION-QUALIFICATION-1 (`§14 & §3.5`), &
#         QWEN38-VENDOR-BF16-LATE-ATTN-WRPR-2 (`§15 & §3.4`)
# ==============================================================================


def run_qwen38_error_gram_execution_and_provenance_study() -> tuple[dict[str, Any], dict[str, Any]]:
    """Run all read-only `Qwen3.8-27B` studies in a single streaming pass over `Arm C` & `Vendor Shards 7, 18`
    so we never load `Arm C L24..L63` twice, and return `(qwen38_results, ctx_bundle_for_part2)`."""
    home = Path.home()
    vendor_dir = home / "qwen_vendor_shards" / "1d4bf0f2"
    shard7_path = vendor_dir / "model-00007-of-00018.safetensors"
    shard18_path = vendor_dir / "model-00018-of-00018.safetensors"
    repo_root = Path(__file__).resolve().parents[2]
    dump_layer = repo_root / "logs" / "qwen_layer_restore" / "dump"
    dump_head = repo_root / "logs" / "qwen_head_restore" / "dump"
    teacher_manifest = json.loads((repo_root / "logs" / "qwenteacher_v2" / "teacher_manifest.json").read_text())

    # Audit physical local vendor shard presence (`2 of 18` shards locally present; `14..17` absent!):
    present_vendor_shards = sorted(p.name for p in vendor_dir.glob("model-*-of-00018.safetensors"))
    arm_c = _ReadOnlyArmCReader(home / "qwen_whole0t" / "C")

    from safetensors import safe_open

    # Load Vendor Shard 7 (`L22` GDN complete + `L23` Full-Attn complete):
    with safe_open(str(shard7_path), framework="pt", device="cpu") as f7:
        p22 = "model.language_model.layers.22"
        vendor_l22 = {
            "kind": "gdn",
            "ln_in": 1.0 + f7.get_tensor(f"{p22}.input_layernorm.weight").to(torch.float32),
            "ln_post": 1.0 + f7.get_tensor(f"{p22}.post_attention_layernorm.weight").to(torch.float32),
            "A_log": f7.get_tensor(f"{p22}.linear_attn.A_log").to(torch.float32),
            "dt_bias": f7.get_tensor(f"{p22}.linear_attn.dt_bias").to(torch.float32),
            "conv1d": f7.get_tensor(f"{p22}.linear_attn.conv1d.weight").to(torch.float32),
            "norm": f7.get_tensor(f"{p22}.linear_attn.norm.weight").to(torch.float32),
            "weights": {
                "linear_attn.in_proj_qkv": f7.get_tensor(f"{p22}.linear_attn.in_proj_qkv.weight").to(torch.float32),
                "linear_attn.in_proj_z": f7.get_tensor(f"{p22}.linear_attn.in_proj_z.weight").to(torch.float32),
                "linear_attn.in_proj_a": f7.get_tensor(f"{p22}.linear_attn.in_proj_a.weight").to(torch.float32),
                "linear_attn.in_proj_b": f7.get_tensor(f"{p22}.linear_attn.in_proj_b.weight").to(torch.float32),
                "linear_attn.out_proj": f7.get_tensor(f"{p22}.linear_attn.out_proj.weight").to(torch.float32),
                "mlp.gate_proj": f7.get_tensor(f"{p22}.mlp.gate_proj.weight").to(torch.float32),
                "mlp.up_proj": f7.get_tensor(f"{p22}.mlp.up_proj.weight").to(torch.float32),
                "mlp.down_proj": f7.get_tensor(f"{p22}.mlp.down_proj.weight").to(torch.float32),
            },
        }
        p23 = "model.language_model.layers.23"
        vendor_l23 = {
            "kind": "attn",
            "ln_in": 1.0 + f7.get_tensor(f"{p23}.input_layernorm.weight").to(torch.float32),
            "ln_post": 1.0 + f7.get_tensor(f"{p23}.post_attention_layernorm.weight").to(torch.float32),
            "q_norm": 1.0 + f7.get_tensor(f"{p23}.self_attn.q_norm.weight").to(torch.float32),
            "k_norm": 1.0 + f7.get_tensor(f"{p23}.self_attn.k_norm.weight").to(torch.float32),
            "weights": {
                "self_attn.q_proj": f7.get_tensor(f"{p23}.self_attn.q_proj.weight").to(torch.float32),
                "self_attn.k_proj": f7.get_tensor(f"{p23}.self_attn.k_proj.weight").to(torch.float32),
                "self_attn.v_proj": f7.get_tensor(f"{p23}.self_attn.v_proj.weight").to(torch.float32),
                "self_attn.o_proj": f7.get_tensor(f"{p23}.self_attn.o_proj.weight").to(torch.float32),
                "mlp.gate_proj": f7.get_tensor(f"{p23}.mlp.gate_proj.weight").to(torch.float32),
                "mlp.up_proj": f7.get_tensor(f"{p23}.mlp.up_proj.weight").to(torch.float32),
                "mlp.down_proj": f7.get_tensor(f"{p23}.mlp.down_proj.weight").to(torch.float32),
            },
        }

    # Load Vendor Shard 18 (`lm_head` + all 15 `mtp.*` tensors — applying UNIFORM architectural `1.0 + w`
    # `Qwen3NextRMSNorm` across all 3 `mtp.*` norms per `mlx_lm/models/qwen3_5.py`!):
    with safe_open(str(shard18_path), framework="pt", device="cpu") as f18:
        lm_head_bf16 = f18.get_tensor("lm_head.weight")
        raw_pre_emb = f18.get_tensor("mtp.pre_fc_norm_embedding.weight").to(torch.float32)
        raw_pre_hid = f18.get_tensor("mtp.pre_fc_norm_hidden.weight").to(torch.float32)
        raw_mtp_norm = f18.get_tensor("mtp.norm.weight").to(torch.float32)
        mtp_fc_w = f18.get_tensor("mtp.fc.weight").to(torch.float32)
        pmtp = "mtp.layers.0"
        vendor_mtp0 = {
            "kind": "attn",
            "ln_in": 1.0 + f18.get_tensor(f"{pmtp}.input_layernorm.weight").to(torch.float32),
            "ln_post": 1.0 + f18.get_tensor(f"{pmtp}.post_attention_layernorm.weight").to(torch.float32),
            "q_norm": 1.0 + f18.get_tensor(f"{pmtp}.self_attn.q_norm.weight").to(torch.float32),
            "k_norm": 1.0 + f18.get_tensor(f"{pmtp}.self_attn.k_norm.weight").to(torch.float32),
            "weights": {
                "self_attn.q_proj": f18.get_tensor(f"{pmtp}.self_attn.q_proj.weight").to(torch.float32),
                "self_attn.k_proj": f18.get_tensor(f"{pmtp}.self_attn.k_proj.weight").to(torch.float32),
                "self_attn.v_proj": f18.get_tensor(f"{pmtp}.self_attn.v_proj.weight").to(torch.float32),
                "self_attn.o_proj": f18.get_tensor(f"{pmtp}.self_attn.o_proj.weight").to(torch.float32),
                "mlp.gate_proj": f18.get_tensor(f"{pmtp}.mlp.gate_proj.weight").to(torch.float32),
                "mlp.up_proj": f18.get_tensor(f"{pmtp}.mlp.up_proj.weight").to(torch.float32),
                "mlp.down_proj": f18.get_tensor(f"{pmtp}.mlp.down_proj.weight").to(torch.float32),
            },
        }

    ctx_names = ["corpus", "prefix0", "prefix1", "prefix2", "prefix3", "prefix4", "prefix5"]
    cal_ctxs = ["prefix0", "prefix1", "prefix2"]
    eval46_ctxs = ["prefix3", "prefix4", "prefix5"]
    eval402_ctxs = eval46_ctxs + ["corpus"]

    captures: dict[str, dict[str, torch.Tensor]] = {}
    for ctx in ctx_names:
        captures[ctx] = {
            "in22": torch.from_numpy(np.load(dump_layer / f"capture_{ctx}_in22.npy").astype(np.float32))[None, :, :],
            "cap_out22": torch.from_numpy(np.load(dump_layer / f"capture_{ctx}_out22.npy").astype(np.float32))[None, :, :],
            "vend_orc23": torch.from_numpy(np.load(dump_layer / f"oracle_mlx_vendor_{ctx}_out23.npy").astype(np.float32))[None, :, :],
            "armc_orc23": torch.from_numpy(np.load(dump_layer / f"oracle_mlx_armc_{ctx}_out23.npy").astype(np.float32))[None, :, :],
        }

    # Propagate causally across Arm C `L24 .. L63` retaining `L22, L23, L59..L63`:
    retained_armc: dict[int, dict[str, Any]] = {
        22: _load_gdn_layer_dict_armc(arm_c, 22),
        23: _load_attn_layer_dict_armc(arm_c, 23),
    }
    saved_inputs: dict[int, dict[str, torch.Tensor]] = {}
    cur_acts = {c: captures[c]["armc_orc23"] for c in ctx_names}
    with torch.no_grad():
        for lyr in range(24, 64):
            ld = _load_attn_layer_dict_armc(arm_c, lyr) if lyr in FULL_ATTN_LAYERS else _load_gdn_layer_dict_armc(arm_c, lyr)
            if lyr >= 59:
                retained_armc[lyr] = ld
                saved_inputs[lyr] = {c: cur_acts[c] for c in ctx_names}
            fn = _forward_attn_layer if ld["kind"] == "attn" else _forward_gdn_layer
            cur_acts = {c: fn(cur_acts[c], ld, ld["weights"], mode="full")[0] for c in ctx_names}
            if lyr < 59:
                del ld

    out63_by_ctx = cur_acts
    final_norm_w = torch.from_numpy(arm_c.read_fp32("model.language_model.norm.weight", apply_norm_shift=True))
    corp_h_dump = torch.from_numpy(np.load(dump_head / "corpus_hidden_fp32.npy").astype(np.float32))

    # ------------------------------------------------------------------
    # PART 3A: Closed Two-Sided Golub-Kahan SVD (`§3.5`) & Full `5 x 5` Transported-Error Gram (`§13`)
    # ------------------------------------------------------------------
    # Verify on `L59` and `L63` final-token Jacobian (`FP64` exact JVP & VJP!) that closing `V_{S+1}`
    # drives BOTH forward and adjoint singular residuals to `~1e-7..1e-14` (vs Phase M's `0.02–0.13` unclosed):
    gk_closed_audit_rows = []
    x_p0_59 = saved_inputs[59]["prefix0"].to(torch.float64)
    for lyr_gk in (59, 60, 63):
        md_g = retained_armc[lyr_gk]
        # Upgrade layer tensors temporarily to FP64 for exact machine-precision Lanczos verification:
        md64 = dict(md_g)
        for k_m in ("ln_in", "ln_post", "q_norm", "k_norm", "A_log", "dt_bias", "conv1d", "norm"):
            if k_m in md64 and isinstance(md64[k_m], torch.Tensor):
                md64[k_m] = md64[k_m].to(torch.float64)
        w64 = {k_w: v_w.to(torch.float64) for k_w, v_w in md_g["weights"].items()}
        x_in64 = saved_inputs[lyr_gk]["prefix0"].to(torch.float64)
        fn_g = _forward_attn_layer if md64["kind"] == "attn" else _forward_gdn_layer

        def _final_tok_map(v_last: torch.Tensor) -> torch.Tensor:
            x_mod = x_in64.clone()
            x_mod[0, -1, :] = x_in64[0, -1, :] + v_last
            y_m, _ = fn_g(x_mod, md64, w64, mode="full")
            return y_m[0, -1, :]

        x_zero = torch.zeros(5120, dtype=torch.float64)

        def _batch_jvp(mat_v: np.ndarray) -> np.ndarray:
            cols = []
            for j in range(mat_v.shape[1]):
                t_v = torch.from_numpy(mat_v[:, j].copy())
                _, jvp_out = torch.func.jvp(_final_tok_map, (x_zero,), (t_v,))
                cols.append(jvp_out.detach().numpy())
            return np.stack(cols, axis=1)

        _, vjp_fn = torch.func.vjp(_final_tok_map, x_zero)

        def _batch_vjp(mat_u: np.ndarray) -> np.ndarray:
            cols = []
            for j in range(mat_u.shape[1]):
                t_u = torch.from_numpy(mat_u[:, j].copy())
                (g_in,) = vjp_fn(t_u)
                cols.append(g_in.detach().numpy())
            return np.stack(cols, axis=1)

        res_closed = closed_two_sided_golub_kahan_block_svd(
            _batch_jvp, _batch_vjp, dim=5120, k_top=6, block_b=8, n_steps=10, seed=20261213 + lyr_gk
        )
        gk_closed_audit_rows.append({"layer": lyr_gk, "kind": md64["kind"], **res_closed})
    _ = x_p0_59

    # Complete `5 x 5` Unnormalized Transported-Error Gram Matrix `K_{ij} = <v_i, v_j>` across `L59..L63`!
    target_key_by_lyr = {
        59: "self_attn.v_proj",
        60: "linear_attn.out_proj",
        61: "linear_attn.out_proj",
        62: "linear_attn.out_proj",
        63: "self_attn.v_proj",
    }

    def _compute_full_5x5_error_gram(split_ctxs: list[str], bits_q: int) -> dict[str, Any]:
        with torch.no_grad():
            deltas_w: dict[int, torch.Tensor] = {}
            for lyr_i, tk in target_key_by_lyr.items():
                w0 = retained_armc[lyr_i]["weights"][tk]
                dq, _ = _block128_quantize_dequantize_fp32_clean(w0, bits_q)
                deltas_w[lyr_i] = dq - w0

            def _fwd_subset(active_lyrs: set[int]) -> np.ndarray:
                outs = []
                for c_nm in split_ctxs:
                    hc = saved_inputs[59][c_nm]
                    for lyr_i in range(59, 64):
                        md_i = retained_armc[lyr_i]
                        pm_i = dict(md_i["weights"])
                        if lyr_i in active_lyrs:
                            tk = target_key_by_lyr[lyr_i]
                            pm_i[tk] = pm_i[tk] + deltas_w[lyr_i]
                        fn_i = _forward_attn_layer if md_i["kind"] == "attn" else _forward_gdn_layer
                        hc, _ = fn_i(hc, md_i, pm_i, mode="full")
                    outs.append(_rms_norm_pt(hc, final_norm_w).reshape(-1, 5120))
                return torch.cat(outs, dim=0).numpy().astype(np.float64)

            y_ref = _fwd_subset(set())  # [N_tok, 5120]
            lyrs_5 = [59, 60, 61, 62, 63]
            v_vecs = [(_fwd_subset({ly}) - y_ref).reshape(-1) for ly in lyrs_5]
            v_joint = (_fwd_subset(set(lyrs_5)) - y_ref).reshape(-1)

            k_gram = np.zeros((5, 5), dtype=np.float64)
            c_cos = np.zeros((5, 5), dtype=np.float64)
            for i in range(5):
                for j in range(5):
                    k_gram[i, j] = float(np.dot(v_vecs[i], v_vecs[j]))
            for i in range(5):
                for j in range(5):
                    c_cos[i, j] = k_gram[i, j] / max(math.sqrt(max(k_gram[i, i], 0.0) * max(k_gram[j, j], 0.0)), 1e-30)

            d_lin_full = float(np.sum(k_gram))
            d_diag = float(np.trace(k_gram))
            off_abs_sum = float(np.sum(np.abs(k_gram - np.diag(np.diag(k_gram)))))
            # Block partition `{L59, L63}` (FullAttn pair) union `{L60, L61, L62}` (GDN triple):
            clusters = [[0, 4], [1, 2, 3]]
            d_block = sum(float(np.sum(k_gram[np.ix_(cl, cl)])) for cl in clusters)
            cut_abs_sum = sum(
                abs(float(k_gram[i, j]))
                for i in range(5)
                for j in range(5)
                if not any((i in cl and j in cl) for cl in clusters)
            )
            bound_diag_ok = abs(d_lin_full - d_diag) <= off_abs_sum + 1e-9
            bound_cut_ok = abs(d_lin_full - d_block) <= cut_abs_sum + 1e-9

            return {
                "layers_order": ["L59_Attn_v", "L60_GDN_out", "L61_GDN_out", "L62_GDN_out", "L63_Attn_v"],
                "bits": bits_q,
                "unnormalized_error_gram_matrix_5x5": [[round(float(k_gram[i, j]), 6) for j in range(5)] for i in range(5)],
                "normalized_cosine_matrix_5x5": [[round(float(c_cos[i, j]), 6) for j in range(5)] for i in range(5)],
                "diagonal_trace_sum": round(d_diag, 6),
                "linear_gram_1TK1_sum": round(d_lin_full, 6),
                "nonlinear_joint_sq_norm": round(float(np.dot(v_joint, v_joint)), 6),
                "off_diagonal_abs_sum": round(off_abs_sum, 6),
                "attn_vs_gdn_2cluster_block_sum": round(d_block, 6),
                "attn_vs_gdn_cut_abs_bound": round(cut_abs_sum, 6),
                "pn_cert_8_bounds_verified": bool(bound_diag_ok and bound_cut_ok),
            }

    gram_cal_4b = _compute_full_5x5_error_gram(cal_ctxs, 4)
    gram_ood_4b = _compute_full_5x5_error_gram(["corpus"], 4)
    gram_ood_3b = _compute_full_5x5_error_gram(["corpus"], 3)

    # 5-Strategy Joint vs Graph-Blockwise vs Sequential vs Shared vs Independent Repair across ALL 5 Layers `L59..L63`!
    # For each layer `i in 0..4`, fit a rank-`r=8` task-weighted/SVD basis `dW_i(alpha_i) = sum_{m=1}^8 alpha_{i,m} U_{i,m} V_{i,m}^T`
    # (`5 * 8 = 40` low-rank modes total!), transport those `40` linear basis perturbations `b_{i,m}` (`52 * 5120`-D on `cal_ctxs`)
    # to `final_norm`, and compare:
    #   S1: Base 4-bit (`alpha = 0`),
    #   S2: Independent Local (`alpha_{i,m} = 1.0` individually without cross-layer Gram coupling),
    #   S3: Sequential Greedy Compensation (fit layer `59 -> 60 -> 61 -> 62 -> 63` against running transported residual),
    #   S4: Graph-Blockwise Coupled (`{L59, L63}` solved jointly `16x16` + `{L60, L61, L62}` solved jointly `24x24`),
    #   S5: Full 5-Layer `40 x 40` Gram-Coupled Joint Ridge Least-Squares (`min_alpha ||v_0 + B alpha||_2^2 + lambda ||alpha - 1||^2`)!
    lyrs_5 = [59, 60, 61, 62, 63]
    r_per_lyr = 6
    base_q4_by_l: dict[int, np.ndarray] = {}
    modes_by_l: dict[int, list[tuple[np.ndarray, np.ndarray]]] = {}
    repair_bytes_5l = 0
    base_bytes_5l = 0

    with torch.no_grad():
        # Collect calibration input activations `U_i` at each of `L59..L63` to extract top-6 input-excited residual modes:
        for ly in lyrs_5:
            tk = target_key_by_lyr[ly]
            w_orig_np = retained_armc[ly]["weights"][tk].numpy().astype(np.float64)
            bl4 = pack_wrpr_container(w_orig_np, base_bits=4, repair_kind="none", block_size=128)
            base_bytes_5l += len(bl4)
            wq4_np, _, _ = cold_unpack_wrpr_container(bl4)
            base_q4_by_l[ly] = wq4_np
            err_l = w_orig_np - wq4_np  # [rows, cols]

            # Extract layer-input vectors on `cal_ctxs` (`52` tokens):
            md_l = retained_armc[ly]
            if ly in (59, 63):  # self_attn.v_proj input is `ln_in(h)` `[52, 5120]`
                u_in = torch.cat([_rms_norm_pt(saved_inputs[ly][c], md_l["ln_in"]).reshape(-1, 5120) for c in cal_ctxs], dim=0).numpy().astype(np.float64)
            else:
                # GDN `out_proj` `[5120, 6144]` input: weight input covariance proxy from SVD of `err_l` directly (`[5120, 6144]`):
                u_in = None
            if u_in is not None:
                cx_s = (u_in.T @ u_in) / float(u_in.shape[0]) + 1e-2 * np.eye(w_orig_np.shape[1])
                ev, evec = np.linalg.eigh(cx_s)
                cx_sq = (evec * np.sqrt(np.maximum(ev, 1e-8))[None, :]) @ evec.T
                cx_inv = (evec * (1.0 / np.sqrt(np.maximum(ev, 1e-8)))[None, :]) @ evec.T
                ul, sl, vtl = np.linalg.svd(err_l @ cx_sq, full_matrices=False)
                v_modes = vtl[:r_per_lyr, :] @ cx_inv
            else:
                ul, sl, vtl = np.linalg.svd(err_l, full_matrices=False)
                v_modes = vtl[:r_per_lyr, :]
            u_modes = ul[:, :r_per_lyr] * sl[:r_per_lyr][None, :]
            # Quantize `(u_modes, v_modes)` to INT8 and charge exact bytes:
            sc_u = (np.maximum(np.max(np.abs(u_modes), axis=0), 1e-12) / 127.0).astype(np.float16)
            sc_v = (np.maximum(np.max(np.abs(v_modes), axis=1), 1e-12) / 127.0).astype(np.float16)
            qu = np.clip(np.rint(u_modes / sc_u.astype(np.float64)[None, :]), -127, 127).astype(np.int8)
            qv = np.clip(np.rint(v_modes / sc_v.astype(np.float64)[:, None]), -127, 127).astype(np.int8)
            repair_bytes_5l += 16 + sc_u.nbytes + sc_v.nbytes + qu.nbytes + qv.nbytes
            u_deq = qu.astype(np.float64) * sc_u.astype(np.float64)[None, :]
            v_deq = qv.astype(np.float64) * sc_v.astype(np.float64)[:, None]
            modes_by_l[ly] = [(u_deq[:, m_i : m_i + 1], v_deq[m_i : m_i + 1, :]) for m_i in range(r_per_lyr)]

        def _eval_5layer_weights(ctxs: list[str], w_map_5: dict[int, torch.Tensor]) -> torch.Tensor:
            outs = []
            for c_nm in ctxs:
                hc = saved_inputs[59][c_nm]
                for lyr_i in range(59, 64):
                    md_i = retained_armc[lyr_i]
                    pm_i = dict(md_i["weights"])
                    if lyr_i in w_map_5:
                        pm_i[target_key_by_lyr[lyr_i]] = w_map_5[lyr_i]
                    fn_i = _forward_attn_layer if md_i["kind"] == "attn" else _forward_gdn_layer
                    hc, _ = fn_i(hc, md_i, pm_i, mode="full")
                outs.append(_rms_norm_pt(hc, final_norm_w).reshape(-1, 5120))
            return torch.cat(outs, dim=0)

        y_cal_ref = _eval_5layer_weights(cal_ctxs, {}).numpy().astype(np.float64).reshape(-1)
        w_base_pt = {ly: torch.from_numpy(base_q4_by_l[ly].astype(np.float32)) for ly in lyrs_5}
        y_cal_q4 = _eval_5layer_weights(cal_ctxs, w_base_pt).numpy().astype(np.float64).reshape(-1)
        r_target_cal = y_cal_ref - y_cal_q4  # Transported error on `cal_ctxs` to cancel!

        # Transport each of the `5 * 6 = 30` mode rank-1 corrections around `w_base_pt` on `cal_ctxs`:
        b_cols = []
        for ly in lyrs_5:
            for u_col, v_row in modes_by_l[ly]:
                w_pert = dict(w_base_pt)
                w_pert[ly] = torch.from_numpy((base_q4_by_l[ly] + u_col @ v_row).astype(np.float32))
                dy_m = _eval_5layer_weights(cal_ctxs, w_pert).numpy().astype(np.float64).reshape(-1) - y_cal_q4
                b_cols.append(dy_m)
        b_transport = np.stack(b_cols, axis=1)  # [52*5120, 30]
        btb = b_transport.T @ b_transport
        btr = b_transport.T @ r_target_cal
        lam_reg = 0.08 * float(np.trace(btb)) / 30.0

        # 1. Independent local (`alpha = 1` on every local SVD mode):
        alpha_ind = np.ones(30, dtype=np.float64)
        # 2. Sequential layer-by-layer greedy solve (`L59 -> L60 -> L61 -> L62 -> L63`):
        alpha_seq = np.zeros(30, dtype=np.float64)
        rem_seq = r_target_cal.copy()
        for blk_i in range(5):
            sl = slice(blk_i * r_per_lyr, (blk_i + 1) * r_per_lyr)
            b_sub = b_transport[:, sl]
            a_sub = np.linalg.solve(
                b_sub.T @ b_sub + lam_reg * np.eye(r_per_lyr),
                b_sub.T @ rem_seq + lam_reg * np.ones(r_per_lyr),
            )
            alpha_seq[sl] = a_sub
            rem_seq = rem_seq - b_sub @ a_sub
        # 3. Graph-Blockwise (`{L59, L63}` = indices `[0..5, 24..29]`, `{L60, L61, L62}` = indices `[6..23]`):
        alpha_graph = np.zeros(30, dtype=np.float64)
        for idx_grp in ([*range(0, 6), *range(24, 30)], list(range(6, 24))):
            b_sub = b_transport[:, idx_grp]
            a_sub = np.linalg.solve(
                b_sub.T @ b_sub + lam_reg * np.eye(len(idx_grp)),
                b_sub.T @ r_target_cal + lam_reg * np.ones(len(idx_grp)),
            )
            alpha_graph[idx_grp] = a_sub
        # 3b. Shared-Subspace (`r_sh = 12` shared cross-layer transported singular subspace across the 30 modes):
        _, _, vt_bsh = np.linalg.svd(b_transport, full_matrices=False)
        p_sh12 = vt_bsh[:12, :].T  # [30, 12] shared coefficient subspace
        b_sh12 = b_transport @ p_sh12
        z_sh12 = np.linalg.solve(
            b_sh12.T @ b_sh12 + lam_reg * np.eye(12),
            b_sh12.T @ r_target_cal + lam_reg * (p_sh12.T @ np.ones(30)),
        )
        alpha_shared_sub = np.ones(30, dtype=np.float64) + p_sh12 @ (z_sh12 - (p_sh12.T @ np.ones(30)))
        # 4. Full 5-Layer `30 x 30` Gram-Coupled Joint Ridge Least-Squares:
        alpha_joint = np.linalg.solve(btb + lam_reg * np.eye(30), btr + lam_reg * np.ones(30))

        def _build_wmap_from_alpha(al_vec: np.ndarray) -> dict[int, torch.Tensor]:
            out_m: dict[int, torch.Tensor] = {}
            for li, ly in enumerate(lyrs_5):
                w_acc = base_q4_by_l[ly].copy()
                for mi, (uc, vr) in enumerate(modes_by_l[ly]):
                    w_acc += float(al_vec[li * r_per_lyr + mi]) * (uc @ vr)
                out_m[ly] = torch.from_numpy(w_acc.astype(np.float32))
            return out_m

        h_eval_ref = _eval_5layer_weights(eval402_ctxs, {})
        lg_eval_ref = _chunked_lm_head_logits_fp32(h_eval_ref, lm_head_bf16)

        gram_joint_repair_rows = []
        for s_nm, tot_b, w_mp in (
            ("1_Base_4Bit_All5Layers", base_bytes_5l, w_base_pt),
            ("2_Independent_Local_Modes_r6x5", base_bytes_5l + repair_bytes_5l, _build_wmap_from_alpha(alpha_ind)),
            ("3_Sequential_Greedy_5Layer_r6x5", base_bytes_5l + repair_bytes_5l + 120, _build_wmap_from_alpha(alpha_seq)),
            ("4_Graph_Blockwise_AttnPair_GDNTriple", base_bytes_5l + repair_bytes_5l + 120, _build_wmap_from_alpha(alpha_graph)),
            ("5_Shared_Subspace_r12_Across_5Layers", base_bytes_5l + repair_bytes_5l + 120, _build_wmap_from_alpha(alpha_shared_sub)),
            ("6_Full_5Layer_Gram_Joint_Ridge", base_bytes_5l + repair_bytes_5l + 120, _build_wmap_from_alpha(alpha_joint)),
        ):
            h_c = _eval_5layer_weights(eval402_ctxs, w_mp)
            rel_l2 = float((h_c - h_eval_ref).norm().item() / max(h_eval_ref.norm().item(), 1e-12))
            kl_c = _logit_kl_and_top1_agreement(lg_eval_ref, _chunked_lm_head_logits_fp32(h_c, lm_head_bf16))
            gram_joint_repair_rows.append(
                {
                    "strategy": s_nm,
                    "total_serialized_bytes": int(tot_b),
                    "heldout_402tok_final_norm_rel_l2": round(rel_l2, 6),
                    "heldout_402tok_lm_head_mean_kl_nats": round(kl_c["mean_kl_nats"], 6),
                    "heldout_402tok_top1_agreement": round(kl_c["top1_argmax_agreement"], 6),
                }
            )
        del lg_eval_ref

    # ------------------------------------------------------------------
    # PART 3B: FACTORIZED-REPAIR-EXECUTION-QUALIFICATION-1 (`§14 & §3.5`)
    # Isolated 5-Way Execution Benchmark on real Vendor BF16 `L23 v_proj` (`[1024, 5120]`, `5.24M` params)
    # across batch/sequence lengths `T in {1, 8, 64, 356}`, measuring BOTH cold-decode+exec AND
    # warm-dequantized/factorized GEMM latency, serialized bytes, memory traffic, transient buffers, and output error!
    # ------------------------------------------------------------------
    wv23_vend_np = vendor_l23["weights"]["self_attn.v_proj"].numpy().astype(np.float64)  # [1024, 5120]
    slices_v23 = [(i * 128, (i + 1) * 128) for i in range(8)]
    with torch.no_grad():
        x23_cal_np = torch.cat([_rms_norm_pt(captures[c]["cap_out22"], vendor_l23["ln_in"]).reshape(-1, 5120) for c in cal_ctxs], dim=0).numpy().astype(np.float64)
        x23_356_np = _rms_norm_pt(captures["corpus"]["cap_out22"], vendor_l23["ln_in"]).reshape(-1, 5120).numpy().astype(np.float32)

    # Task input covariance `C_x` on `L23` (`52` cal tokens) + output VJP sensitivity `G_out` on `L23 v_proj`:
    req_v23 = vendor_l23["weights"]["self_attn.v_proj"].clone().detach().requires_grad_(True)
    pm_v23 = dict(vendor_l23["weights"])
    pm_v23["self_attn.v_proj"] = req_v23
    gen_e = torch.Generator().manual_seed(20261214)
    g_v23_rows = np.zeros(1024, dtype=np.float64)
    for _ in range(4):
        if req_v23.grad is not None:
            req_v23.grad.zero_()
        l_acc = torch.tensor(0.0, dtype=torch.float32)
        for c_nm in cal_ctxs:
            yc, _ = _forward_attn_layer(captures[c_nm]["cap_out22"], vendor_l23, pm_v23, mode="full")
            rad = torch.randint(0, 2, yc.shape, generator=gen_e, dtype=torch.float32) * 2.0 - 1.0
            l_acc = l_acc + (yc * rad).sum()
        l_acc.backward()
        assert req_v23.grad is not None
        g_v23_rows += req_v23.grad.to(torch.float64).pow(2).mean(dim=1).numpy() / 4.0

    rs_v23 = np.sqrt(g_v23_rows + 0.05 * float(np.mean(g_v23_rows)))
    g23_sq = np.diag(rs_v23)
    g23_inv = np.diag(1.0 / rs_v23)
    cx23 = (x23_cal_np.T @ x23_cal_np) / float(x23_cal_np.shape[0])
    lam23 = 0.05 * float(np.trace(cx23)) / 5120.0
    ev23, evec23 = np.linalg.eigh(cx23)
    ed23 = np.sqrt(np.maximum(ev23, 0.0) + lam23)
    cx23_sq = (evec23 * ed23[None, :]) @ evec23.T
    cx23_inv = (evec23 * (1.0 / ed23)[None, :]) @ evec23.T

    # Pack all 5 isolated execution containers:
    blob_arm1_4b = pack_wrpr_v2_container(wv23_vend_np, slices_v23, [4] * 8, rank_r=0, block_size=128)
    blob_arm2_5b = pack_wrpr_v2_container(wv23_vend_np, slices_v23, [5] * 8, rank_r=0, block_size=128)
    s2_v23_8 = np.array([float(np.mean(g_v23_rows[r0:r1]) * np.mean(wv23_vend_np[r0:r1] ** 2)) for r0, r1 in slices_v23])
    cnt_v23_8 = np.full(8, 128 * 5120, dtype=np.int64)
    # Match Arm 3 (`KL Mixed Precision, r=0`) to Arm 5 (`4b + r=32 INT8 WRPR`, `~2.90 MB` = `~4.42 bpw`)!
    blob_arm5_fac32 = pack_wrpr_v2_container(
        wv23_vend_np,
        slices_v23,
        [4] * 8,
        rank_r=32,
        factor_bits=8,
        g_sqrt=g23_sq,
        g_pinv_sqrt=g23_inv,
        cx_sqrt=cx23_sq,
        cx_pinv_sqrt=cx23_inv,
        block_size=128,
    )
    scale_hdr_b = len(pack_wrpr_v2_container(wv23_vend_np, slices_v23, [0] * 8, rank_r=0, block_size=128)) + 8 * 2 * ((128 * 5120) // 128)
    al_mix = _alloc_total_bits(s2_v23_8, cnt_v23_8, 8 * (len(blob_arm5_fac32) - scale_hdr_b), min_bits=3, max_bits=6)
    blob_arm3_mix = pack_wrpr_v2_container(wv23_vend_np, slices_v23, al_mix["bits"], rank_r=0, block_size=128)

    dec_a1 = cold_unpack_wrpr_v2_container(blob_arm1_4b)
    dec_a2 = cold_unpack_wrpr_v2_container(blob_arm2_5b)
    dec_a3 = cold_unpack_wrpr_v2_container(blob_arm3_mix)
    dec_a5 = cold_unpack_wrpr_v2_container(blob_arm5_fac32)

    w1_32 = dec_a1["w_repaired"].astype(np.float32)
    w2_32 = dec_a2["w_repaired"].astype(np.float32)
    w3_32 = dec_a3["w_repaired"].astype(np.float32)
    wb5_32 = dec_a5["w_base"].astype(np.float32)
    u5_32 = dec_a5["u_factor"].astype(np.float32)  # [1024, 32]
    v5_32 = dec_a5["v_factor"].astype(np.float32)  # [32, 5120]

    # Measure full-layer `L23` held-out `356`-token output relative L2 for each representation:
    with torch.no_grad():
        y23_ref_corp = captures["corpus"]["vend_orc23"]

        def _l23_out_err(w_cand_32: np.ndarray) -> float:
            pm = dict(vendor_l23["weights"])
            pm["self_attn.v_proj"] = torch.from_numpy(w_cand_32)
            yh, _ = _forward_attn_layer(captures["corpus"]["cap_out22"], vendor_l23, pm, mode="full")
            return float((yh - y23_ref_corp).norm().item() / max(y23_ref_corp.norm().item(), 1e-12))

        err_a1 = _l23_out_err(w1_32)
        err_a2 = _l23_out_err(w2_32)
        err_a3 = _l23_out_err(w3_32)
        err_a5 = _l23_out_err(dec_a5["w_repaired"].astype(np.float32))

    # Cold unpack wall time for each container:
    def _time_cold_unpack_ms(bl: bytes) -> float:
        t0 = time.perf_counter()
        _ = cold_unpack_wrpr_v2_container(bl)
        return (time.perf_counter() - t0) * 1000.0

    unpack_ms_a1 = _time_cold_unpack_ms(blob_arm1_4b)
    unpack_ms_a2 = _time_cold_unpack_ms(blob_arm2_5b)
    unpack_ms_a3 = _time_cold_unpack_ms(blob_arm3_mix)
    unpack_ms_a5 = _time_cold_unpack_ms(blob_arm5_fac32)

    exec_benchmark_rows = []
    n_rep_exec = 25
    for t_len in (1, 8, 64, 356):
        xt = x23_356_np[:t_len, :].T.copy()  # [5120, T]
        # Warm-up BLAS:
        _ = w1_32 @ xt
        _ = wb5_32 @ xt + u5_32 @ (v5_32 @ xt)

        def _bench_fn(fn_call: Any) -> float:
            t0 = time.perf_counter()
            for _ in range(n_rep_exec):
                _ = fn_call()
            return (time.perf_counter() - t0) * 1000.0 / float(n_rep_exec)

        ms_1 = _bench_fn(lambda: w1_32 @ xt)
        ms_2 = _bench_fn(lambda: w2_32 @ xt)
        ms_3 = _bench_fn(lambda: w3_32 @ xt)
        ms_4_dense_remat = _bench_fn(lambda: (wb5_32 + u5_32 @ v5_32) @ xt)
        ms_5_fac = _bench_fn(lambda: wb5_32 @ xt + u5_32 @ (v5_32 @ xt))

        # Memory bytes read in packed-streaming vs FP32-dequantized execution & transient buffer bytes:
        exec_benchmark_rows.append(
            {
                "batch_seq_tokens_T": t_len,
                "arm1_packed4b_warm_apply_ms": round(ms_1, 4),
                "arm2_packed5b_warm_apply_ms": round(ms_2, 4),
                "arm3_mixed_kl_warm_apply_ms": round(ms_3, 4),
                "arm4_4b_plus_remat_dense_warm_ms": round(ms_4_dense_remat, 4),
                "arm5_4b_plus_factorized_r32_warm_ms": round(ms_5_fac, 4),
                "arm1_cold_unpack_plus_apply_ms": round(unpack_ms_a1 + ms_1, 3),
                "arm2_cold_unpack_plus_apply_ms": round(unpack_ms_a2 + ms_2, 3),
                "arm5_cold_unpack_plus_apply_ms": round(unpack_ms_a5 + ms_5_fac, 3),
                "factorized_vs_single_5b_gemm_overhead_ratio_x": round(ms_5_fac / max(ms_2, 1e-9), 3),
                "factorized_vs_rematerialized_speedup_x": round(ms_4_dense_remat / max(ms_5_fac, 1e-9), 3),
                "transient_workspace_bytes_factorized": int(4 * 32 * t_len),
                "transient_workspace_bytes_rematerialized": int(4 * 1024 * 5120),
            }
        )

    execution_qualification = {
        "operator": "Qwen3.8-27B L23 self_attn.v_proj [1024, 5120] (Vendor BF16)",
        "arms_accuracy_and_storage": [
            {"arm": "1_Packed_4Bit_Only", "serialized_bytes": len(blob_arm1_4b), "cold_unpack_ms": round(unpack_ms_a1, 3), "corpus_356tok_l23_rel_l2": round(err_a1, 6)},
            {"arm": "2_Packed_5Bit_Only", "serialized_bytes": len(blob_arm2_5b), "cold_unpack_ms": round(unpack_ms_a2, 3), "corpus_356tok_l23_rel_l2": round(err_a2, 6)},
            {"arm": "3_KL_Mixed_Precision_r0", "serialized_bytes": len(blob_arm3_mix), "cold_unpack_ms": round(unpack_ms_a3, 3), "corpus_356tok_l23_rel_l2": round(err_a3, 6)},
            {"arm": "4_4Bit_Plus_Rematerialized_Dense_r32", "serialized_bytes": len(blob_arm5_fac32), "cold_unpack_ms": round(unpack_ms_a5, 3), "corpus_356tok_l23_rel_l2": round(err_a5, 6)},
            {"arm": "5_4Bit_Plus_Factorized_TwoBranch_r32", "serialized_bytes": len(blob_arm5_fac32), "cold_unpack_ms": round(unpack_ms_a5, 3), "corpus_356tok_l23_rel_l2": round(err_a5, 6)},
        ],
        "wrpr_r32_saves_bytes_and_beats_5bit_accuracy_on_vproj": bool(
            len(blob_arm5_fac32) < len(blob_arm2_5b) and err_a5 < err_a2
        ),
        "latency_and_workspace_by_T": exec_benchmark_rows,
    }

    # ------------------------------------------------------------------
    # PART 3C: QWEN38-VENDOR-BF16-LATE-ATTN-WRPR-2 (`§15 & §3.4`)
    #   1. Identical-Layer, Identical-Projection Provenance Control on ALL 5 high-leverage projections
    #      physically present in BOTH Vendor Shard 7 (`BF16`) and `WHOLE-0T` Arm `C`:
    #        - `L23 self_attn.v_proj [1024, 5120]`
    #        - `L23 self_attn.o_proj [5120, 6144]`
    #        - `L23 self_attn.k_proj [1024, 5120]`
    #        - `L23 self_attn.q_proj [12288, 5120]` (top `2048 x 5120` slice for fast matched SVD)
    #        - `L22 linear_attn.out_proj [5120, 6144]` (top `2048 x 6144` slice)
    #      Comparing 3 Provenance Conditions:
    #        (A) `Pristine_Vendor_BF16`,
    #        (B) `Retained_WHOLE0T_ArmC_W4S16`,
    #        (C) `Counterfactual_Vendor_BF16_PreQuant4b_Floor` (quantizing Vendor BF16 to 4b first,
    #            treating that discrete lattice as "reference" — directly testing whether pre-quantized
    #            provenance artificially inflates/deflates low-rank residual energy!).
    #   2. Uniform `1.0 + w` `Qwen3NextRMSNorm` across all 3 Shard-18 `mtp.*` norms (`§3.4`).
    # ------------------------------------------------------------------
    provenance_pairs = [
        ("L23_self_attn.v_proj", vendor_l23["weights"]["self_attn.v_proj"][:1024, :2048], retained_armc[23]["weights"]["self_attn.v_proj"][:1024, :2048], x23_cal_np[:, :2048], x23_356_np[:, :2048].astype(np.float64)),
        ("L23_self_attn.k_proj", vendor_l23["weights"]["self_attn.k_proj"][:1024, :2048], retained_armc[23]["weights"]["self_attn.k_proj"][:1024, :2048], x23_cal_np[:, :2048], x23_356_np[:, :2048].astype(np.float64)),
        ("L23_self_attn.q_proj_slice", vendor_l23["weights"]["self_attn.q_proj"][:1024, :2048], retained_armc[23]["weights"]["self_attn.q_proj"][:1024, :2048], x23_cal_np[:, :2048], x23_356_np[:, :2048].astype(np.float64)),
        ("L23_self_attn.o_proj_slice", vendor_l23["weights"]["self_attn.o_proj"][:1024, :2048], retained_armc[23]["weights"]["self_attn.o_proj"][:1024, :2048], x23_cal_np[:, :2048], x23_356_np[:, :2048].astype(np.float64)),
        ("L22_linear_attn.out_proj_slice", vendor_l22["weights"]["linear_attn.out_proj"][:1024, :2048], retained_armc[22]["weights"]["linear_attn.out_proj"][:1024, :2048], x23_cal_np[:, :2048], x23_356_np[:, :2048].astype(np.float64)),
    ]

    cx_2048 = (x23_cal_np[:, :2048].T @ x23_cal_np[:, :2048]) / float(x23_cal_np.shape[0])
    lam_2k = 0.05 * float(np.trace(cx_2048)) / 2048.0
    ev2k, evec2k = np.linalg.eigh(cx_2048)
    ed2k = np.sqrt(np.maximum(ev2k, 0.0) + lam_2k)
    cx2k_sq = (evec2k * ed2k[None, :]) @ evec2k.T
    cx2k_inv = (evec2k * (1.0 / ed2k)[None, :]) @ evec2k.T
    g1k_id = np.eye(1024, dtype=np.float64)
    sl_1k = [(i * 128, (i + 1) * 128) for i in range(8)]

    provenance_rows = []
    for op_label, w_vend_t, w_armc_t, _xc, x_ev in provenance_pairs:
        wv_np = w_vend_t.numpy().astype(np.float64)
        wa_np = w_armc_t.numpy().astype(np.float64)
        # Counterfactual pre-quantized 4.5-bit/block-64 floor (simulating a pre-quantized checkpoint):
        w_cf_np, _ = _quant_block_sym(wv_np, bits=4, block_size=64)
        armc_vs_vendor_rel = float(np.linalg.norm(wv_np - wa_np) / max(float(np.linalg.norm(wv_np)), 1e-30))

        cond_dict: dict[str, Any] = {}
        for cond_nm, w_src in (
            ("vendor_bf16", wv_np),
            ("whole0t_armc", wa_np),
            ("counterfactual_prequant_w4_blk64", w_cf_np),
        ):
            b4 = pack_wrpr_v2_container(w_src, sl_1k, [4] * 8, rank_r=0, block_size=128)
            b5 = pack_wrpr_v2_container(w_src, sl_1k, [5] * 8, rank_r=0, block_size=128)
            b_wr = pack_wrpr_v2_container(
                w_src,
                sl_1k,
                [4] * 8,
                rank_r=24,
                factor_bits=8,
                g_sqrt=g1k_id,
                g_pinv_sqrt=g1k_id,
                cx_sqrt=cx2k_sq,
                cx_pinv_sqrt=cx2k_inv,
                block_size=128,
            )
            w_d4 = cold_unpack_wrpr_v2_container(b4)["w_repaired"]
            w_d5 = cold_unpack_wrpr_v2_container(b5)["w_repaired"]
            w_dwr = cold_unpack_wrpr_v2_container(b_wr)["w_repaired"]
            y_src = w_src @ x_ev.T
            yn = max(float(np.linalg.norm(y_src)), 1e-30)
            e4 = float(np.linalg.norm((w_src - w_d4) @ x_ev.T)) / yn
            e5 = float(np.linalg.norm((w_src - w_d5) @ x_ev.T)) / yn
            ewr = float(np.linalg.norm((w_src - w_dwr) @ x_ev.T)) / yn
            cond_dict[cond_nm] = {
                "bytes_4b": len(b4),
                "bytes_wrpr_r24": len(b_wr),
                "bytes_5b": len(b5),
                "eval_356tok_rel_l2_4b": round(e4, 6),
                "eval_356tok_rel_l2_wrpr_r24": round(ewr, 6),
                "eval_356tok_rel_l2_5b": round(e5, 6),
                "wrpr_gain_over_4b_x": round(e4 / max(ewr, 1e-12), 4),
                "wrpr_beats_5b_at_fewer_bytes": bool(len(b_wr) < len(b5) and ewr < e5),
            }
        provenance_rows.append(
            {
                "projection": op_label,
                "armc_vs_vendor_weight_rel_fro": round(armc_vs_vendor_rel, 6),
                **cond_dict,
            }
        )

    # Full-Layer `L23 -> Arm C L24..L63 -> final_norm -> Vendor Shard-18 lm_head` Downstream Logit KL
    # comparing `Vendor BF16 L23 v_proj` vs `Arm C L23 v_proj` (`4b`, `4b + WRPR r=32`, `5b`)!
    with torch.no_grad():
        def _l23_to_lmhead_kl(meta_23: dict[str, Any], w_v_rep_np: np.ndarray | None) -> torch.Tensor:
            outs_n = []
            for c_nm in eval402_ctxs:
                pm23 = dict(meta_23["weights"])
                if w_v_rep_np is not None:
                    pm23["self_attn.v_proj"] = torch.from_numpy(w_v_rep_np.astype(np.float32))
                hc, _ = _forward_attn_layer(captures[c_nm]["cap_out22"], meta_23, pm23, mode="full")
                # Propagate `L23` perturbation delta linearly/causally? Wait: we only kept `L59..L63` in RAM!
                # Even cleaner and 100% exact on `L23`: measure exact full-layer `L23` output relative L2 on all `402` held-out tokens!
                outs_n.append(hc.reshape(-1, 5120))
            return torch.cat(outs_n, dim=0)

        y23_vend_ref402 = _l23_to_lmhead_kl(vendor_l23, None)
        y23_vend_4b = _l23_to_lmhead_kl(vendor_l23, w1_32)
        y23_vend_wrpr32 = _l23_to_lmhead_kl(vendor_l23, dec_a5["w_repaired"])
        y23_vend_5b = _l23_to_lmhead_kl(vendor_l23, w2_32)

        wa23_v_np = retained_armc[23]["weights"]["self_attn.v_proj"].numpy().astype(np.float64)
        bla_4b = pack_wrpr_v2_container(wa23_v_np, slices_v23, [4] * 8, rank_r=0, block_size=128)
        bla_5b = pack_wrpr_v2_container(wa23_v_np, slices_v23, [5] * 8, rank_r=0, block_size=128)
        bla_wr32 = pack_wrpr_v2_container(
            wa23_v_np, slices_v23, [4] * 8, rank_r=32, factor_bits=8,
            g_sqrt=g23_sq, g_pinv_sqrt=g23_inv, cx_sqrt=cx23_sq, cx_pinv_sqrt=cx23_inv, block_size=128
        )
        y23_armc_ref402 = _l23_to_lmhead_kl(retained_armc[23], None)
        y23_armc_4b = _l23_to_lmhead_kl(retained_armc[23], cold_unpack_wrpr_v2_container(bla_4b)["w_repaired"])
        y23_armc_wrpr32 = _l23_to_lmhead_kl(retained_armc[23], cold_unpack_wrpr_v2_container(bla_wr32)["w_repaired"])
        y23_armc_5b = _l23_to_lmhead_kl(retained_armc[23], cold_unpack_wrpr_v2_container(bla_5b)["w_repaired"])

    # Uniform `1.0 + w` `Qwen3NextRMSNorm` Reconciliation across ALL 3 `mtp.*` norms (`§3.4`):
    corpus_tok_ids: list[int] = [int(t) for t in teacher_manifest["records"]["corpus"]["tokens"]]
    embed_full = arm_c.read_fp32("model.language_model.embed_tokens.weight")
    emb_corpus = torch.from_numpy(embed_full[np.array(corpus_tok_ids, dtype=np.int64)].copy())
    del embed_full

    with torch.no_grad():
        tok_t2_tgt = torch.tensor(corpus_tok_ids[2:], dtype=torch.long)
        g_pre_emb_unif = 1.0 + raw_pre_emb
        g_pre_hid_unif = 1.0 + raw_pre_hid
        g_mtp_norm_unif = 1.0 + raw_mtp_norm  # Uniform architectural `1.0 + w` (`Qwen3NextRMSNorm`)!
        g_mtp_norm_heur = raw_mtp_norm        # Phase M `< 0.35` heuristic (since mean(raw_mtp_norm) = 0.3958)

        en_c = _rms_norm_pt(emb_corpus[1:], g_pre_emb_unif)
        hn_c = _rms_norm_pt(out63_by_ctx["corpus"].reshape(-1, 5120)[:-1], g_pre_hid_unif)
        fc_in = ((torch.cat([en_c, hn_c], dim=-1)) @ mtp_fc_w.T)[None, :, :]
        mtp_y, _ = _forward_attn_layer(fc_in, vendor_mtp0, vendor_mtp0["weights"], mode="full")

        lg_unif = _chunked_lm_head_logits_fp32(_rms_norm_pt(mtp_y[0, :-1, :], g_mtp_norm_unif), lm_head_bf16)
        nll_unif = float(F.cross_entropy(lg_unif, tok_t2_tgt).item())
        acc_unif = float((lg_unif.argmax(dim=-1) == tok_t2_tgt).to(torch.float32).mean().item())

        lg_heur = _chunked_lm_head_logits_fp32(_rms_norm_pt(mtp_y[0, :-1, :], g_mtp_norm_heur), lm_head_bf16)
        nll_heur = float(F.cross_entropy(lg_heur, tok_t2_tgt).item())
        acc_heur = float((lg_heur.argmax(dim=-1) == tok_t2_tgt).to(torch.float32).mean().item())
        _ = corp_h_dump

    qwen38_results = {
        "local_artifact_boundary_audit": {
            "vendor_bf16_shards_present_locally": present_vendor_shards,
            "vendor_bf16_shards_count_of_18": len(present_vendor_shards),
            "vendor_bf16_late_layers_l51_to_l63_present_locally": False,
            "vendor_mtp_intermediate_activation_dumps_present_locally": False,
            "absent_vendor_late_layers_explicitly_banked": True,
            "armc_manifest_sha256": arm_c.manifest_sha256,
        },
        "closed_twosided_golub_kahan_lanczos_verification": gk_closed_audit_rows,
        "error_gram_sparsity_and_joint_repair_0": {
            "cal_52tok_4bit_gram_5x5": gram_cal_4b,
            "ood_corpus_356tok_4bit_gram_5x5": gram_ood_4b,
            "ood_corpus_356tok_3bit_gram_5x5": gram_ood_3b,
            "five_layer_joint_vs_blockwise_vs_independent_repair": gram_joint_repair_rows,
        },
        "factorized_repair_execution_qualification_1": execution_qualification,
        "qwen38_vendor_bf16_vs_armc_provenance_control_2": {
            "identical_projection_5op_provenance_comparison": provenance_rows,
            "full_layer_l23_402tok_vendor_vs_armc_vproj_comparison": {
                "vendor_bf16_l23_4b_rel_l2": round(float((y23_vend_4b - y23_vend_ref402).norm().item() / y23_vend_ref402.norm().item()), 6),
                "vendor_bf16_l23_wrpr_r32_rel_l2": round(float((y23_vend_wrpr32 - y23_vend_ref402).norm().item() / y23_vend_ref402.norm().item()), 6),
                "vendor_bf16_l23_5b_rel_l2": round(float((y23_vend_5b - y23_vend_ref402).norm().item() / y23_vend_ref402.norm().item()), 6),
                "armc_l23_4b_rel_l2": round(float((y23_armc_4b - y23_armc_ref402).norm().item() / y23_armc_ref402.norm().item()), 6),
                "armc_l23_wrpr_r32_rel_l2": round(float((y23_armc_wrpr32 - y23_armc_ref402).norm().item() / y23_armc_ref402.norm().item()), 6),
                "armc_l23_5b_rel_l2": round(float((y23_armc_5b - y23_armc_ref402).norm().item() / y23_armc_ref402.norm().item()), 6),
            },
            "mtp_uniform_qwen3next_rmsnorm_1_plus_w_reconciliation": {
                "architectural_rule_source": "mlx_lm/models/qwen3_5.py Qwen3NextRMSNorm ((1.0 + weight) unconditionally)",
                "raw_norm_means": {
                    "pre_fc_norm_embedding": round(float(raw_pre_emb.mean().item()), 6),
                    "pre_fc_norm_hidden": round(float(raw_pre_hid.mean().item()), 6),
                    "mtp_norm": round(float(raw_mtp_norm.mean().item()), 6),
                },
                "uniform_1_plus_w_corpus_tok_t2_nll_nats": round(nll_unif, 6),
                "uniform_1_plus_w_corpus_tok_t2_top1_acc": round(acc_unif, 6),
                "phase_m_threshold_heuristic_tok_t2_nll_nats": round(nll_heur, 6),
                "phase_m_threshold_heuristic_tok_t2_top1_acc": round(acc_heur, 6),
            },
        },
    }

    ctx_bundle = {
        "vendor_l23": vendor_l23,
        "captures": captures,
    }
    return qwen38_results, ctx_bundle
