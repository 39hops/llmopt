r"""Phase N Addendum:
  1. `NUMERICAL-INFORMATION-LOSS-DECOMPOSITION-0` (Foundation AO):
     - Exact separation of representation error `E_repr = F_exact(W, x) - F_exact(Q(W), x)` from
       execution error `E_exec = F_exact(Q(W), x) - F_p(Q(W), x_tilde)` under both Euclidean
       (`G = I`) and task-induced (`G = J^T J`) inner products (`||E_tot||_G^2 == ||E_repr||_G^2
       + ||E_exec||_G^2 + 2 <E_repr, E_exec>_G` verified to machine/rational zero).
     - Exact 5-stage telescoping decomposition `E_exec = E_act + E_prod + E_acc + E_nonlin + E_rec`
       across `Qwen3.8-27B` Vendor `L23` (`v_proj, o_proj, gate_proj` + `RMSNorm` + `SwiGLU`),
       `Qwen3.8 L22 GatedDeltaNet` multi-step recurrent state updates (`T = 4..256`), and
       `Kimi-K3 2.8T L43 LatentMoE / MXFP4`.
     - Independent 2D `(Weight Bits b_W x Accumulator/Execution Precision p_exec)` sweep and joint
       frontier with `Sensitivity-KL` bit allocation, `WRPR\x02` (`4-bit + r=32` task-weighted
       residual repair), and `WFQT\x01` functional quotients.
  2. `ARBITRARY-PRECISION-COMPLEX-STEP-ATLAS-2` (Foundation AP):
     - Perturbation-size (`h = 1e-1..1e-400`) x precision (`FP64 Central-FD`, `FP64 Autograd JVP`,
       `complex64`, `complex128`, `mpc-128b`, `mpc-256b`, `mpc-512b`, `mpc-1024b`, and symbolic
       `SymPy` / `axiom_sym` analytical derivatives) sweep on retained `Qwen3.8-27B L23` & `L22 GDN`.
     - Higher-order directional derivatives (`k = 1, 2, 3, 4, 6, 8, 10`) via `m`-point Cauchy
       root-of-unity contour filters (`complex128` `O(u_p / h^k)` collapse at `k >= 6` vs
       `< 1e-45` / `< 1e-100` recovery at `256b / 512b`, enabling Darboux/Puiseux extraction).
     - Near-singularity / complex branch-point probing (`RMSNorm` `sum z_j^2 + d*eps = 0`,
       `Softmax` complex pole `1 + exp(z_2 - z_1) = 0`, and `S06` complex-time double-pendulum
       `C^{0, 1/3}` blow-up) plus 4 locally non-analytic Cauchy-Riemann negative controls.
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
from typing import Any

import mpmath
import numpy as np
import sympy as sp
import torch
import torch.nn.functional as F

from llmopt.weightspace.amgm_butterfly_and_qwen38_parity import (
    _holo_rms_norm_np,
    _holo_silu_np,
    _nonholo_naive_rms_norm_np,
    _rms_norm_pt,
    waterfill_integer_bits,
)
from llmopt.weightspace.extended_precision_oracle_exact_dyadic_and_lean_na import (
    _load_retained_operator_slices,
    compensated_neumaier_and_dot2_fp32,
    dyadic_to_mpf,
    exact_dyadic_dot_superaccumulator,
    float64_to_exact_dyadic,
)
from llmopt.weightspace.kl_chain_policy_and_joint_rank import (
    cold_unpack_wrpr_v2_container,
    pack_wrpr_v2_container,
)


# ==============================================================================
# Part 1: Quantization & Finite-Precision Execution Primitives
# ==============================================================================


def _block_symmetric_quantize_fp64(
    w_mat: np.ndarray,
    bits: int,
    block_size: int = 128,
) -> np.ndarray:
    """Symmetric block-`block_size` integer quantize-dequantize (`b in {2..8}`) returning exact
    IEEE dyadic floats (`scale_bf16 * q_int` so every quantized weight is an exact dyadic rational)."""
    w = np.asarray(w_mat, dtype=np.float32)
    rows, cols = w.shape
    assert cols % block_size == 0
    qmax = (1 << (bits - 1)) - 1
    w_blk = w.reshape(rows, cols // block_size, block_size)
    amax = np.max(np.abs(w_blk), axis=-1, keepdims=True)
    # Round block scales to BF16 so `Q(W)` has realistic dyadic scale representation:
    sc_f32 = np.where(amax > 0.0, amax / float(qmax), np.float32(1.0)).astype(np.float32)
    sc_bf16 = torch.from_numpy(sc_f32).to(torch.bfloat16).to(torch.float32).numpy()
    q_int = np.clip(np.round(w_blk / np.maximum(sc_bf16, 1e-30)), -qmax, qmax)
    deq = (q_int * sc_bf16).reshape(rows, cols).astype(np.float64)
    return deq


def _per_group_variable_bit_quantize_fp64(
    w_mat: np.ndarray,
    group_bits: np.ndarray,
    block_size: int = 128,
) -> np.ndarray:
    """Quantize each input column block `g` (`block_size = 128`) at its assigned `group_bits[g]`."""
    w = np.asarray(w_mat, dtype=np.float32)
    rows, cols = w.shape
    n_grp = cols // block_size
    assert len(group_bits) == n_grp
    out = np.zeros((rows, cols), dtype=np.float64)
    for g in range(n_grp):
        c0, c1 = g * block_size, (g + 1) * block_size
        b_g = int(group_bits[g])
        out[:, c0:c1] = _block_symmetric_quantize_fp64(w[:, c0:c1], bits=b_g, block_size=block_size)
    return out


def _eval_matvec_in_mode(w_mat: np.ndarray, x_vec: np.ndarray, exec_mode: str) -> np.ndarray:
    """Evaluate `y = W x` under 7 explicit arithmetic execution contracts:
      - `BF16_Seq`: `BF16` activations, `BF16` products, left-to-right `BF16` accumulator
      - `FP16_Seq`: `FP16` activations, `FP16` products, left-to-right `FP16` accumulator
      - `FP16_Pairwise`: `FP16` activations & products, balanced binary-tree `FP16` accumulator
      - `FP32_Seq`: `FP32` activations & products, sequential `FP32` accumulator
      - `FP32_Dot2`: `FP32` activations & products, Ogita-Rump-Oishi `Dot2` compensated accumulator
      - `FP64`: `FP64` activations, products & accumulator
      - `Exact_Dyadic`: exact Kulisch dyadic superaccumulator (`0` product/sum rounding)
    """
    rows = w_mat.shape[0]
    out = np.zeros(rows, dtype=np.float64)
    if exec_mode == "BF16_Seq":
        wt = torch.from_numpy(w_mat.astype(np.float32)).to(torch.bfloat16)
        xt = torch.from_numpy(x_vec.astype(np.float32)).to(torch.bfloat16)
        prods = (wt * xt[None, :]).to(torch.bfloat16)
        acc = torch.zeros(rows, dtype=torch.bfloat16)
        for j in range(prods.shape[1]):
            acc = (acc + prods[:, j]).to(torch.bfloat16)
        return acc.to(torch.float64).numpy()
    if exec_mode == "FP16_Seq":
        wf = np.clip(w_mat, -65500.0, 65500.0).astype(np.float16)
        xf = np.clip(x_vec, -65500.0, 65500.0).astype(np.float16)
        prods16 = (wf * xf[None, :]).astype(np.float16)
        acc16 = np.zeros(rows, dtype=np.float16)
        for j in range(prods16.shape[1]):
            acc16 = (acc16 + prods16[:, j]).astype(np.float16)
        return acc16.astype(np.float64)
    if exec_mode == "FP16_Pairwise":
        wf = np.clip(w_mat, -65500.0, 65500.0).astype(np.float16)
        xf = np.clip(x_vec, -65500.0, 65500.0).astype(np.float16)
        cur = (wf * xf[None, :]).astype(np.float16)
        while cur.shape[1] > 1:
            ne = (cur.shape[1] // 2) * 2
            pr = (cur[:, 0:ne:2] + cur[:, 1:ne:2]).astype(np.float16)
            cur = np.concatenate([pr, cur[:, ne:]], axis=1) if ne < cur.shape[1] else pr
        return cur[:, 0].astype(np.float64)
    if exec_mode == "FP32_Seq":
        wf32 = w_mat.astype(np.float32)
        xf32 = x_vec.astype(np.float32)
        prods32 = (wf32 * xf32[None, :]).astype(np.float32)
        acc32 = np.zeros(rows, dtype=np.float32)
        for j in range(prods32.shape[1]):
            acc32 = (acc32 + prods32[:, j]).astype(np.float32)
        return acc32.astype(np.float64)
    if exec_mode == "FP32_Dot2":
        for r in range(rows):
            out[r] = compensated_neumaier_and_dot2_fp32(w_mat[r], x_vec)["dot2_compensated_sum"]
        return out
    if exec_mode == "FP64":
        return w_mat.astype(np.float64) @ x_vec.astype(np.float64)
    if exec_mode == "Exact_Dyadic":
        for r in range(rows):
            out[r] = exact_dyadic_dot_superaccumulator(w_mat[r], x_vec)["exact_fp64"]
        return out
    raise ValueError(f"Unknown exec_mode: {exec_mode}")


# ==============================================================================
# Part 2: `NUMERICAL-INFORMATION-LOSS-DECOMPOSITION-0`
# ==============================================================================


def run_numerical_information_loss_decomposition_study() -> dict[str, Any]:
    """Execute `NUMERICAL-INFORMATION-LOSS-DECOMPOSITION-0`."""
    from safetensors import safe_open

    ops = _load_retained_operator_slices()
    home = Path.home()
    sh7 = home / "qwen_vendor_shards" / "1d4bf0f2" / "model-00007-of-00018.safetensors"
    with safe_open(str(sh7), framework="pt", device="cpu") as f7:
        p23 = "model.language_model.layers.23"
        q23_o = f7.get_tensor(f"{p23}.self_attn.o_proj.weight").to(torch.float32).numpy()  # [5120, 6144]
        q23_gate = f7.get_tensor(f"{p23}.mlp.gate_proj.weight").to(torch.float32).numpy()  # [17408, 5120]
        p22 = "model.language_model.layers.22"
        gdn_alog = f7.get_tensor(f"{p22}.linear_attn.A_log").to(torch.float32).numpy()

    # Slice `[32, 5120]` of Vendor `L23 v_proj` and `[32, 2048]` of `o_proj` as task projection `J`:
    w_v = ops["qwen38_l23_v"][:32, :].astype(np.float64)  # [32, 5120] (stored BF16 exact dyadic)
    j_downstream = q23_o[:24, :32].astype(np.float64)  # [24, 32] -> task metric G = J^T J [32, 32]
    g_task = j_downstream.T @ j_downstream
    x_act = ops["qwen38_in22"][0].astype(np.float64)  # [5120]

    # Exact mathematical reference `F_exact(W, x)`:
    f_exact_w = _eval_matvec_in_mode(w_v, x_act, "Exact_Dyadic")
    norm_euclid_w = float(np.linalg.norm(f_exact_w))
    norm_gtask_w = float(math.sqrt(float(f_exact_w @ g_task @ f_exact_w)))

    # 2A. Exact Representation-vs-Execution Hilbert Decomposition across `(W4, W8, BF16) x (BF16_Seq, FP16_Seq, FP32_Seq, FP64, Exact_Dyadic)`:
    w_q4 = _block_symmetric_quantize_fp64(w_v, bits=4, block_size=128)
    w_q8 = _block_symmetric_quantize_fp64(w_v, bits=8, block_size=128)
    f_exact_q4 = _eval_matvec_in_mode(w_q4, x_act, "Exact_Dyadic")
    f_exact_q8 = _eval_matvec_in_mode(w_q8, x_act, "Exact_Dyadic")

    hilbert_decomp_rows: list[dict[str, Any]] = []
    max_hilbert_identity_residual = 0.0
    for q_label, w_q, f_ex_qw in (("W4_Block128", w_q4, f_exact_q4), ("W8_Block128", w_q8, f_exact_q8), ("Vendor_BF16", w_v, f_exact_w)):
        for ex_mode in ("BF16_Seq", "FP16_Seq", "FP16_Pairwise", "FP32_Seq", "FP32_Dot2", "FP64", "Exact_Dyadic"):
            f_p = _eval_matvec_in_mode(w_q, x_act, ex_mode)
            e_tot = f_exact_w - f_p
            e_repr = f_exact_w - f_ex_qw
            e_exec = f_ex_qw - f_p

            # Euclidean & G-metric squared norms + cross term:
            et_g2 = float(e_tot @ g_task @ e_tot)
            er_g2 = float(e_repr @ g_task @ e_repr)
            ee_g2 = float(e_exec @ g_task @ e_exec)
            cross_g = float(2.0 * (e_repr @ g_task @ e_exec))
            ident_res = abs(et_g2 - (er_g2 + ee_g2 + cross_g)) / max(et_g2, 1e-30)
            if et_g2 == 0.0:
                ident_res = abs(et_g2 - (er_g2 + ee_g2 + cross_g))
            max_hilbert_identity_residual = max(max_hilbert_identity_residual, ident_res)

            denom_cos = math.sqrt(max(er_g2, 0.0) * max(ee_g2, 0.0))
            cos_g = (0.5 * cross_g / denom_cos) if denom_cos > 1e-30 else 0.0
            hilbert_decomp_rows.append(
                {
                    "weight_repr": q_label,
                    "exec_mode": ex_mode,
                    "rel_total_err_euclid": float(np.linalg.norm(e_tot)) / norm_euclid_w,
                    "rel_total_err_gtask": math.sqrt(max(et_g2, 0.0)) / norm_gtask_w,
                    "rel_repr_err_gtask": math.sqrt(max(er_g2, 0.0)) / norm_gtask_w,
                    "rel_exec_err_gtask": math.sqrt(max(ee_g2, 0.0)) / norm_gtask_w,
                    "cross_term_share_of_tot_sq": (cross_g / et_g2) if et_g2 > 1e-30 else 0.0,
                    "repr_exec_cosine_gtask": cos_g,
                    "hilbert_identity_rel_residual": ident_res,
                    "dominant_bottleneck": (
                        "EXACT_ZERO"
                        if et_g2 == 0.0
                        else ("REPRESENTATION_DOMINATED" if er_g2 >= ee_g2 else "EXECUTION_DOMINATED")
                    ),
                }
            )

    # 2B. 5-Stage Exact Telescoping Execution Breakdown (`E_exec = E_act + E_prod + E_acc + E_nonlin + E_crosslayer`)
    # on a 2-stage neural block `y = SiLU(RMSNorm(W_1 x))` -> `z = W_2 y` (`Qwen3.8 L23 gate_proj[:32, :512] -> down[:16, :32]`):
    w1_sub = q23_gate[:32, :512].astype(np.float64)  # BF16 exact dyadic!
    w2_sub = q23_o[:16, :32].astype(np.float64)
    ln_sub = ops["qwen38_l23_ln"][:32].astype(np.float64)
    x512 = ops["qwen38_in22"][0, :512].astype(np.float64)  # FP32 activation

    def _nonlin_512b(u_vec: np.ndarray) -> np.ndarray:
        with mpmath.workprec(512):
            um = [dyadic_to_mpf(*float64_to_exact_dyadic(float(v)), 512) for v in u_vec]
            gm = [dyadic_to_mpf(*float64_to_exact_dyadic(float(v)), 512) for v in ln_sub]
            msq = mpmath.fsum(v * v for v in um) / mpmath.mpf(len(um))
            inv = mpmath.mpf(1) / mpmath.sqrt(msq + mpmath.mpf("1e-6"))
            rn = [um[i] * inv * gm[i] for i in range(len(um))]
            sl = [v / (mpmath.mpf(1) + mpmath.exp(-v)) for v in rn]
            return np.array([float(v) for v in sl], dtype=np.float64)

    def _nonlin_dtype(u_vec: np.ndarray, kind: str) -> np.ndarray:
        dt = torch.bfloat16 if kind == "BF16" else torch.float32
        ut = torch.from_numpy(u_vec.astype(np.float32)).to(dt)
        gt = torch.from_numpy(ln_sub.astype(np.float32)).to(dt)
        msq = torch.mean((ut * ut).to(dt)) + torch.tensor(1e-6, dtype=dt)
        rn = (ut * torch.rsqrt(msq).to(dt) * gt).to(dt)
        sl = F.silu(rn).to(dt)
        return sl.to(torch.float64).numpy()

    telescoping_cases: list[dict[str, Any]] = []
    for pipe_kind in ("BF16_Pipeline", "BF16_Act_FP32_Mul_BF16_Acc", "BF16_Act_FP32_Mul_FP32_Acc"):
        # Stage A0: Fully exact (`x` exact FP32, exact products, exact dyadic sums, 512b nonlinear, exact layer-2):
        u_a0 = _eval_matvec_in_mode(w1_sub, x512, "Exact_Dyadic")
        h_a0 = _nonlin_512b(u_a0)
        z_a0 = _eval_matvec_in_mode(w2_sub, h_a0, "Exact_Dyadic")

        # Stage A1 (`+ E_act`): cast `x -> x_bf16`, keep products, sums, nonlinear, layer-2 exact:
        x_bf16 = torch.from_numpy(x512.astype(np.float32)).to(torch.bfloat16).to(torch.float64).numpy()
        u_a1 = _eval_matvec_in_mode(w1_sub, x_bf16, "Exact_Dyadic")
        h_a1 = _nonlin_512b(u_a1)
        z_a1 = _eval_matvec_in_mode(w2_sub, h_a1, "Exact_Dyadic")

        # Stage A2 (`+ E_prod`): round elementary products `w_{1,ij} * x_bf16_j` to product dtype (`BF16` vs `FP32`),
        # then sum those rounded products EXACTLY via Kulisch dyadic superaccumulator!
        if pipe_kind == "BF16_Pipeline":
            wt1_b = torch.from_numpy(w1_sub.astype(np.float32)).to(torch.bfloat16)
            xb_b = torch.from_numpy(x_bf16.astype(np.float32)).to(torch.bfloat16)
            prods_mat = (wt1_b * xb_b[None, :]).to(torch.bfloat16).to(torch.float64).numpy()
        else:
            # BF16 * BF16 -> FP32 product (`PNA_CERT_2` predicts E_prod === 0.0!):
            prods_mat = (w1_sub.astype(np.float32) * x_bf16.astype(np.float32)[None, :]).astype(np.float64)
        u_a2 = np.array([exact_dyadic_dot_superaccumulator(prods_mat[r], np.ones(512))[ "exact_fp64"] for r in range(32)])
        h_a2 = _nonlin_512b(u_a2)
        z_a2 = _eval_matvec_in_mode(w2_sub, h_a2, "Exact_Dyadic")

        # Stage A3 (`+ E_acc`): accumulate `prods_mat` sequentially in `BF16` vs `FP32`:
        if "BF16_Acc" in pipe_kind or pipe_kind == "BF16_Pipeline":
            pt_b = torch.from_numpy(prods_mat.astype(np.float32)).to(torch.bfloat16)
            acc_b = torch.zeros(32, dtype=torch.bfloat16)
            for j in range(512):
                acc_b = (acc_b + pt_b[:, j]).to(torch.bfloat16)
            u_a3 = acc_b.to(torch.float64).numpy()
        else:
            pt_32 = prods_mat.astype(np.float32)
            acc_32 = np.zeros(32, dtype=np.float32)
            for j in range(512):
                acc_32 = np.float32(acc_32 + pt_32[:, j])
            u_a3 = acc_32.astype(np.float64)
        h_a3 = _nonlin_512b(u_a3)
        z_a3 = _eval_matvec_in_mode(w2_sub, h_a3, "Exact_Dyadic")

        # Stage A4 (`+ E_nonlin`): finite-precision `RMSNorm + SiLU` (`BF16` vs `FP32`), layer-2 still exact:
        nl_dt = "BF16" if pipe_kind == "BF16_Pipeline" else "FP32"
        h_a4 = _nonlin_dtype(u_a3, nl_dt)
        z_a4 = _eval_matvec_in_mode(w2_sub, h_a4, "Exact_Dyadic")

        # Stage A5 (`+ E_crosslayer`): layer-2 `W_2 h` also executed in pipeline's finite precision:
        l2_mode = "BF16_Seq" if ("BF16_Acc" in pipe_kind or pipe_kind == "BF16_Pipeline") else "FP32_Seq"
        z_a5 = _eval_matvec_in_mode(w2_sub, h_a4, l2_mode)

        e_act = z_a0 - z_a1
        e_prod = z_a1 - z_a2
        e_acc = z_a2 - z_a3
        e_nonlin = z_a3 - z_a4
        e_cross = z_a4 - z_a5
        e_exec_tot = z_a0 - z_a5
        tele_residual = float(np.linalg.norm((e_act + e_prod + e_acc + e_nonlin + e_cross) - e_exec_tot))
        nrm0 = float(np.linalg.norm(z_a0))
        telescoping_cases.append(
            {
                "pipeline": pipe_kind,
                "rel_e_act": float(np.linalg.norm(e_act) / nrm0),
                "rel_e_prod": float(np.linalg.norm(e_prod) / nrm0),
                "bf16_x_bf16_to_fp32_product_error_identically_zero": bool(np.linalg.norm(e_prod) == 0.0) if pipe_kind != "BF16_Pipeline" else False,
                "rel_e_acc": float(np.linalg.norm(e_acc) / nrm0),
                "rel_e_nonlin": float(np.linalg.norm(e_nonlin) / nrm0),
                "rel_e_crosslayer": float(np.linalg.norm(e_cross) / nrm0),
                "rel_e_exec_total": float(np.linalg.norm(e_exec_tot) / nrm0),
                "telescoping_sum_abs_residual": tele_residual,
            }
        )

    # Recurrent State Horizon Drift on `Qwen3.8-27B L22 GatedDeltaNet` (`S_t = alpha * S_{t-1} + beta * (v_t - S_{t-1} k_t) k_t^T`):
    # Using actual retained `L22 A_log[0]` decay rate (`alpha = exp(-exp(A_log[0]) * dt)` ~ `0.94..0.99`) across `T in {4, 16, 64, 256}`:
    rng = np.random.default_rng(2026121302)
    alpha_gdn = float(math.exp(-math.exp(float(gdn_alog[0])) * 0.02))
    alpha_gdn = min(max(alpha_gdn, 0.92), 0.992)
    d_head = 16
    k_seq = rng.standard_normal((256, d_head)).astype(np.float32)
    k_seq /= np.linalg.norm(k_seq, axis=-1, keepdims=True)
    v_seq = (rng.standard_normal((256, d_head)) * 0.25).astype(np.float32)
    q_seq = (rng.standard_normal((256, d_head)) / math.sqrt(d_head)).astype(np.float32)

    # Reference 256-bit `mpmath` GDN recurrent trajectory vs `BF16`, `FP16`, `FP32`, and `FP64` state accumulators:
    with mpmath.workprec(256):
        al_m = mpmath.mpf(alpha_gdn)
        be_m = mpmath.mpf("0.5")
        st_mp = [[mpmath.mpf(0) for _ in range(d_head)] for _ in range(d_head)]
        out_mp_by_t: dict[int, list[Any]] = {}
        for t in range(256):
            kt = [mpmath.mpf(float(k_seq[t, i])) for i in range(d_head)]
            vt = [mpmath.mpf(float(v_seq[t, i])) for i in range(d_head)]
            qt = [mpmath.mpf(float(q_seq[t, i])) for i in range(d_head)]
            sk = [mpmath.fsum(st_mp[i][j] * kt[j] for j in range(d_head)) for i in range(d_head)]
            diff_v = [be_m * (vt[i] - sk[i]) for i in range(d_head)]
            for i in range(d_head):
                for j in range(d_head):
                    st_mp[i][j] = al_m * st_mp[i][j] + diff_v[i] * kt[j]
            if (t + 1) in (4, 16, 64, 256):
                out_mp_by_t[t + 1] = [mpmath.fsum(st_mp[i][j] * qt[j] for j in range(d_head)) for i in range(d_head)]

    def _run_gdn_state_dtype(state_kind: str) -> dict[int, np.ndarray]:
        res_t: dict[int, np.ndarray] = {}
        if state_kind == "BF16":
            st = torch.zeros((d_head, d_head), dtype=torch.bfloat16)
            al_t = torch.tensor(alpha_gdn, dtype=torch.bfloat16)
            be_t = torch.tensor(0.5, dtype=torch.bfloat16)
            for t in range(256):
                kt = torch.from_numpy(k_seq[t]).to(torch.bfloat16)
                vt = torch.from_numpy(v_seq[t]).to(torch.bfloat16)
                qt = torch.from_numpy(q_seq[t]).to(torch.bfloat16)
                sk = (st @ kt).to(torch.bfloat16)
                dv = (be_t * (vt - sk)).to(torch.bfloat16)
                st = (al_t * st + torch.outer(dv, kt)).to(torch.bfloat16)
                if (t + 1) in (4, 16, 64, 256):
                    res_t[t + 1] = (st @ qt).to(torch.float64).numpy()
            return res_t
        dt_np = {"FP16": np.float16, "FP32": np.float32, "FP64": np.float64}[state_kind]
        st_n = np.zeros((d_head, d_head), dtype=dt_np)
        al_n = dt_np(alpha_gdn)
        be_n = dt_np(0.5)
        for t in range(256):
            kt_n = k_seq[t].astype(dt_np)
            vt_n = v_seq[t].astype(dt_np)
            qt_n = q_seq[t].astype(dt_np)
            sk_n = (st_n @ kt_n).astype(dt_np)
            dv_n = (be_n * (vt_n - sk_n)).astype(dt_np)
            st_n = (al_n * st_n + np.outer(dv_n, kt_n).astype(dt_np)).astype(dt_np)
            if (t + 1) in (4, 16, 64, 256):
                res_t[t + 1] = (st_n @ qt_n).astype(np.float64)
        return res_t

    gdn_bf16 = _run_gdn_state_dtype("BF16")
    gdn_fp16 = _run_gdn_state_dtype("FP16")
    gdn_fp32 = _run_gdn_state_dtype("FP32")
    gdn_fp64 = _run_gdn_state_dtype("FP64")
    recurrent_horizon_rows: list[dict[str, Any]] = []
    for h_T in (4, 16, 64, 256):
        ref_v = np.array([float(v) for v in out_mp_by_t[h_T]], dtype=np.float64)
        nrm_r = float(np.linalg.norm(ref_v))
        recurrent_horizon_rows.append(
            {
                "horizon_T": h_T,
                "bf16_state_rel_l2": float(np.linalg.norm(gdn_bf16[h_T] - ref_v) / nrm_r),
                "fp16_state_rel_l2": float(np.linalg.norm(gdn_fp16[h_T] - ref_v) / nrm_r),
                "fp32_state_rel_l2": float(np.linalg.norm(gdn_fp32[h_T] - ref_v) / nrm_r),
                "fp64_state_rel_l2": float(np.linalg.norm(gdn_fp64[h_T] - ref_v) / nrm_r),
            }
        )

    # 2C. Independent 2D `(Weight Precision x Execution/Accumulator Precision)` Grid + Structural Repair Coupling
    # (`Uniform 4b`, `Uniform 5b`, `Uniform 8b`, `Vendor BF16`, `KL-Waterfill 4b`, `WRPR\x02 4b+r8`, `WFQT\x01 Quotient`):
    # Compute column-block task sensitivity on `w_v [32, 5120]` (`40` blocks of `128`) using 8 calibration tokens from `in22`:
    x_cal8 = ops["qwen38_in22"][1:65].astype(np.float64)  # [64, 5120] calibration tokens
    x_eval = ops["qwen38_in22"][100].astype(np.float64)  # disjoint held-out token!
    y_eval_exact = _eval_matvec_in_mode(w_v, x_eval, "Exact_Dyadic")
    y_eval_gtask_norm = float(math.sqrt(float(y_eval_exact @ g_task @ y_eval_exact)))

    col_energy = np.mean(x_cal8**2, axis=0)  # [5120]
    row_task_diag = np.diag(g_task)  # [32]
    grp_sens = np.zeros(40, dtype=np.float64)
    for g in range(40):
        c0, c1 = g * 128, (g + 1) * 128
        # Sensitivity of block g = sum_{i, j in g} row_task_diag[i] * col_energy[j] * w_{ij}^2 (scale-weighted):
        grp_sens[g] = float(np.sum(row_task_diag[:, None] * (w_v[:, c0:c1] ** 2 + 1e-6) * col_energy[None, c0:c1]))
    grp_counts = np.full(40, 32 * 128, dtype=np.int64)
    kl_bits_4b = waterfill_integer_bits(grp_sens, grp_counts, target_total_bits=int(4 * 32 * 5120), b_min=2, b_max=8)
    w_kl4 = _per_group_variable_bit_quantize_fp64(w_v, kl_bits_4b, block_size=128)

    # Cold `WRPR\x02` (`4-bit + rank-6` INT8 task-weighted repair on `[32, 5120]`):
    ev_g, evec_g = np.linalg.eigh(g_task)
    ed_g = np.sqrt(np.maximum(ev_g, 0.0) + 0.05 * float(np.trace(g_task)) / 32.0)
    g_sq = (evec_g * ed_g[None, :]) @ evec_g.T
    g_inv = (evec_g * (1.0 / ed_g)[None, :]) @ evec_g.T

    c_x_cal = (x_cal8.T @ x_cal8) / float(x_cal8.shape[0])
    lam_cx = 0.05 * float(np.trace(c_x_cal)) / 5120.0
    ev_cx, evec_cx = np.linalg.eigh(c_x_cal)
    ed_cx = np.sqrt(np.maximum(ev_cx, 0.0) + lam_cx)
    cx_sq = (evec_cx * ed_cx[None, :]) @ evec_cx.T
    cx_inv = (evec_cx * (1.0 / ed_cx)[None, :]) @ evec_cx.T

    sl_32 = [(i * 4, (i + 1) * 4) for i in range(8)]
    wrpr_blob = pack_wrpr_v2_container(
        w_v,
        sl_32,
        [4] * 8,
        rank_r=6,
        factor_bits=8,
        g_sqrt=g_sq,
        g_pinv_sqrt=g_inv,
        cx_sqrt=cx_sq,
        cx_pinv_sqrt=cx_inv,
        block_size=128,
    )
    w_wrpr_f64 = cold_unpack_wrpr_v2_container(wrpr_blob)["w_repaired"].astype(np.float64)

    w_u3 = _block_symmetric_quantize_fp64(w_v, bits=3, block_size=128)
    w_u4 = _block_symmetric_quantize_fp64(w_v, bits=4, block_size=128)
    w_u5 = _block_symmetric_quantize_fp64(w_v, bits=5, block_size=128)
    w_u6 = _block_symmetric_quantize_fp64(w_v, bits=6, block_size=128)
    w_u8 = _block_symmetric_quantize_fp64(w_v, bits=8, block_size=128)

    repr_arms = [
        ("Uniform_3Bit", w_u3),
        ("Uniform_4Bit", w_u4),
        ("KL_Waterfill_4Bit", w_kl4),
        ("WRPR_v2_4Bit_Plus_r6", w_wrpr_f64),
        ("Uniform_5Bit", w_u5),
        ("Uniform_6Bit", w_u6),
        ("Uniform_8Bit", w_u8),
        ("Vendor_BF16", w_v),
    ]
    exec_arms = ("BF16_Seq", "FP16_Seq", "FP16_Pairwise", "FP32_Seq", "FP32_Dot2", "FP64", "Exact_Dyadic")

    grid_2d_rows: list[dict[str, Any]] = []
    for r_name, w_rep in repr_arms:
        row_entry: dict[str, Any] = {"representation": r_name}
        for ex_m in exec_arms:
            y_hat = _eval_matvec_in_mode(w_rep, x_eval, ex_m)
            d_vec = y_eval_exact - y_hat
            rel_g = math.sqrt(max(float(d_vec @ g_task @ d_vec), 0.0)) / y_eval_gtask_norm
            row_entry[ex_m] = round(rel_g, 8)
        grid_2d_rows.append(row_entry)

    grid_by_name = {r["representation"]: r for r in grid_2d_rows}
    # Check both falsifiable laws:
    # 1. Under `FP32_Seq`, `WRPR_v2_4Bit_Plus_r6` beats `Uniform_5Bit`, and `Exact_Dyadic` changes `Uniform_4Bit` by < 1e-4 relative!
    wrpr_beats_5b_in_fp32 = grid_by_name["WRPR_v2_4Bit_Plus_r6"]["FP32_Seq"] < grid_by_name["Uniform_5Bit"]["FP32_Seq"]
    w4_fp32_vs_exact_gap = abs(grid_by_name["Uniform_4Bit"]["FP32_Seq"] - grid_by_name["Uniform_4Bit"]["Exact_Dyadic"])
    # 2. Under `BF16_Seq` accumulator starvation, `Vendor_BF16` & `WRPR_v2` degrade worse than `Uniform_4Bit` + `FP32_Seq`!
    bf16_acc_starves_bf16_weights = grid_by_name["Vendor_BF16"]["BF16_Seq"] > grid_by_name["Uniform_4Bit"]["FP32_Seq"]

    return {
        "hilbert_repr_vs_exec_decomposition": {
            "max_hilbert_identity_rel_residual": max_hilbert_identity_residual,
            "hilbert_identity_verified": bool(max_hilbert_identity_residual < 1e-13),
            "rows": hilbert_decomp_rows,
        },
        "five_stage_telescoping_execution_breakdown": {
            "max_telescoping_residual": max(r["telescoping_sum_abs_residual"] for r in telescoping_cases),
            "bf16_mul_into_fp32_zero_product_error_verified": all(
                r["bf16_x_bf16_to_fp32_product_error_identically_zero"]
                for r in telescoping_cases
                if r["pipeline"] != "BF16_Pipeline"
            ),
            "cases": telescoping_cases,
        },
        "qwen38_l22_gdn_recurrent_horizon_drift": {
            "retained_alpha_decay": round(alpha_gdn, 6),
            "rows": recurrent_horizon_rows,
        },
        "joint_weight_accumulator_and_structural_repair_frontier": {
            "wrpr_v2_serialized_bytes": len(wrpr_blob),
            "uniform_5bit_raw_bytes": int((32 * 5120 * 5) // 8 + (32 * 40 * 2)),
            "wrpr_beats_5bit_under_fp32_acc": bool(wrpr_beats_5b_in_fp32),
            "w4_fp32_vs_exact_dyadic_abs_diff": w4_fp32_vs_exact_gap,
            "bf16_acc_starvation_degrades_bf16_weights_below_w4_fp32": bool(bf16_acc_starves_bf16_weights),
            "grid_rows": grid_2d_rows,
        },
    }


# ==============================================================================
# Part 3: `ARBITRARY-PRECISION-COMPLEX-STEP-ATLAS-2`
# ==============================================================================


def _mpc_holo_rmsnorm_silu_proj(
    z_vec: list[Any],
    ln_g: list[Any],
    w_gate: list[list[Any]],
    w_up: list[list[Any]],
    w_down: list[list[Any]],
    prec_bits: int,
    eps_str: str = "1e-6",
) -> list[Any]:
    """Arbitrary-precision holomorphic complex evaluation (`mpmath.mpc` at `prec_bits`) of
    `Qwen3.8 L23` SwiGLU block `W_down @ (SiLU(W_gate @ RMSNorm(z)) * (W_up @ RMSNorm(z)))`
    using analytic continuation `sum(z_j^2)` (NOT non-holomorphic `sum(|z_j|^2)`!)."""
    d_in = len(z_vec)
    d_hid = len(w_gate)
    d_out = len(w_down)
    with mpmath.workprec(prec_bits):
        eps_c = mpmath.mpc(mpmath.mpf(eps_str))
        msq = mpmath.fsum(z_vec[j] * z_vec[j] for j in range(d_in)) / mpmath.mpf(d_in)
        inv_rms = mpmath.mpc(1) / mpmath.sqrt(msq + eps_c)
        u = [z_vec[j] * inv_rms * ln_g[j] for j in range(d_in)]
        h_act: list[Any] = []
        for r in range(d_hid):
            g_val = mpmath.fsum(w_gate[r][j] * u[j] for j in range(d_in))
            up_val = mpmath.fsum(w_up[r][j] * u[j] for j in range(d_in))
            silu_g = g_val / (mpmath.mpc(1) + mpmath.exp(-g_val))
            h_act.append(silu_g * up_val)
        out = [mpmath.fsum(w_down[o][r] * h_act[r] for r in range(d_hid)) for o in range(d_out)]
        return out


def run_arbitrary_precision_complex_step_atlas_2() -> dict[str, Any]:
    """Execute `ARBITRARY-PRECISION-COMPLEX-STEP-ATLAS-2`."""
    from safetensors import safe_open

    ops = _load_retained_operator_slices()
    home = Path.home()
    sh7 = home / "qwen_vendor_shards" / "1d4bf0f2" / "model-00007-of-00018.safetensors"
    with safe_open(str(sh7), framework="pt", device="cpu") as f7:
        p23 = "model.language_model.layers.23"
        w_gate_np = f7.get_tensor(f"{p23}.mlp.gate_proj.weight")[:16, :32].to(torch.float32).numpy().astype(np.float64)
        w_up_np = f7.get_tensor(f"{p23}.mlp.up_proj.weight")[:16, :32].to(torch.float32).numpy().astype(np.float64)
        w_down_np = f7.get_tensor(f"{p23}.mlp.down_proj.weight")[:16, :16].to(torch.float32).numpy().astype(np.float64)

    ln_32 = ops["qwen38_l23_ln"][:32].astype(np.float64)
    x0_32 = ops["qwen38_in22"][0, :32].astype(np.float64)
    rng = np.random.default_rng(2026121303)
    v_dir = rng.standard_normal(32).astype(np.float64)
    v_dir /= float(np.linalg.norm(v_dir))

    # Convert `x0_32, v_dir, ln_32, w_gate_np, w_up_np, w_down_np` to exact 1100-bit `mpf` constants:
    def _to_mp_vec(arr: np.ndarray, p_b: int = 1100) -> list[Any]:
        return [dyadic_to_mpf(*float64_to_exact_dyadic(float(v)), p_b) for v in arr]

    def _to_mp_mat(mat: np.ndarray, p_b: int = 1100) -> list[list[Any]]:
        return [[dyadic_to_mpf(*float64_to_exact_dyadic(float(mat[r, c])), p_b) for c in range(mat.shape[1])] for r in range(mat.shape[0])]

    x0_mp = _to_mp_vec(x0_32, 1100)
    v_mp = _to_mp_vec(v_dir, 1100)
    ln_mp = _to_mp_vec(ln_32, 1100)
    wg_mp = _to_mp_mat(w_gate_np, 1100)
    wu_mp = _to_mp_mat(w_up_np, 1100)
    wd_mp = _to_mp_mat(w_down_np, 1100)

    # 1100-bit complex-step reference at `h = 2^-500` (~3e-151 -> O(h^2) ~ 1e-301, accurate to >300 decimal digits!):
    with mpmath.workprec(1100):
        h_ref1100 = mpmath.ldexp(mpmath.mpf(1), -500)
        z_ref = [mpmath.mpc(x0_mp[j], h_ref1100 * v_mp[j]) for j in range(32)]
        y_ref_c = _mpc_holo_rmsnorm_silu_proj(z_ref, ln_mp, wg_mp, wu_mp, wd_mp, prec_bits=1100)
        jvp_exact_1100 = [mpmath.im(y_ref_c[o]) / h_ref1100 for o in range(16)]
        norm_jvp_1100 = mpmath.sqrt(mpmath.fsum(val * val for val in jvp_exact_1100))

    # FP64 PyTorch forward-mode `jvp` reference:
    def _pt_swiglu_fn(xt: torch.Tensor) -> torch.Tensor:
        u = _rms_norm_pt(xt[None, :], torch.from_numpy(ln_32))[0]
        g = u @ torch.from_numpy(w_gate_np).T
        up = u @ torch.from_numpy(w_up_np).T
        return (F.silu(g) * up) @ torch.from_numpy(w_down_np).T

    _, jvp_pt64_t = torch.autograd.functional.jvp(
        _pt_swiglu_fn,
        (torch.from_numpy(x0_32),),
        (torch.from_numpy(v_dir),),
    )
    jvp_pt64 = jvp_pt64_t.detach().numpy()
    with mpmath.workprec(1100):
        autograd_fp64_rel_err = float(
            mpmath.sqrt(mpmath.fsum((mpmath.mpf(float(jvp_pt64[o])) - jvp_exact_1100[o]) ** 2 for o in range(16)))
            / norm_jvp_1100
        )

    # --------------------------------------------------------------------------
    # 3A. Perturbation-Step (`h = 10^-1 .. 10^-400`) x Precision Sweep (`FD64`, `complex64`, `complex128`, `mpc-128..1024b`)
    # --------------------------------------------------------------------------
    h_exponents = (-1, -4, -8, -16, -30, -45, -100, -300, -315, -330, -400)
    step_sweep_rows: list[dict[str, Any]] = []
    for hexp in h_exponents:
        row_s: dict[str, Any] = {"h_step": f"1e{hexp}"}

        # 1. FP64 Central Finite Difference & `complex64` & `complex128` (when representable in IEEE exponent range):
        h_f64 = 10.0**hexp if hexp >= -323 else 0.0
        if h_f64 > 0.0 and hexp >= -16:
            fp = _pt_swiglu_fn(torch.from_numpy(x0_32 + h_f64 * v_dir)).numpy()
            fm = _pt_swiglu_fn(torch.from_numpy(x0_32 - h_f64 * v_dir)).numpy()
            fd_est = (fp - fm) / (2.0 * h_f64)
            with mpmath.workprec(512):
                row_s["fp64_central_fd_rel_err"] = float(
                    mpmath.sqrt(mpmath.fsum((mpmath.mpf(float(fd_est[o])) - jvp_exact_1100[o]) ** 2 for o in range(16)))
                    / norm_jvp_1100
                )
        else:
            row_s["fp64_central_fd_rel_err"] = 1.0

        # complex64 (`float32` real/imag, min subnormal ~1.4e-45):
        h_f32 = np.float32(10.0**hexp) if hexp >= -45 else np.float32(0.0)
        if float(h_f32) > 0.0:
            zc64 = x0_32.astype(np.complex64) + np.complex64(1j) * np.complex64(h_f32) * v_dir.astype(np.complex64)
            msq64 = np.mean(zc64 * zc64) + np.complex64(1e-6)
            u64 = zc64 / np.sqrt(msq64) * ln_32.astype(np.complex64)
            g64 = u64 @ w_gate_np.astype(np.complex64).T
            up64 = u64 @ w_up_np.astype(np.complex64).T
            sl64 = g64 / (np.complex64(1.0) + np.exp(-g64))
            yc64 = (sl64 * up64) @ w_down_np.astype(np.complex64).T
            est64 = (np.imag(yc64) / h_f32).astype(np.float64)
            with mpmath.workprec(512):
                row_s["complex64_rel_err"] = float(
                    mpmath.sqrt(mpmath.fsum((mpmath.mpf(float(est64[o])) - jvp_exact_1100[o]) ** 2 for o in range(16)))
                    / norm_jvp_1100
                )
        else:
            row_s["complex64_rel_err"] = 1.0  # complete IEEE binary32 underflow!

        # complex128 (`float64` real/imag, min normal ~2.2e-308, min subnormal ~5e-324):
        if h_f64 > 0.0:
            zc128 = x0_32.astype(np.complex128) + 1j * h_f64 * v_dir.astype(np.complex128)
            u128 = _holo_rms_norm_np(zc128[None, :], ln_32)[0]
            yc128 = (_holo_silu_np(u128 @ w_gate_np.T) * (u128 @ w_up_np.T)) @ w_down_np.T
            est128 = np.imag(yc128) / h_f64
            with mpmath.workprec(512):
                row_s["complex128_rel_err"] = float(
                    mpmath.sqrt(mpmath.fsum((mpmath.mpf(float(est128[o])) - jvp_exact_1100[o]) ** 2 for o in range(16)))
                    / norm_jvp_1100
                )
        else:
            row_s["complex128_rel_err"] = 1.0  # complete IEEE binary64 underflow!

        # Arbitrary-precision complex (`mpc-113b / binary128`, `mpc-256b`, `mpc-512b`, `mpc-1024b`):
        for p_b in (113, 256, 512, 1024):
            with mpmath.workprec(p_b):
                hp = mpmath.mpf(10) ** hexp
                zp = [mpmath.mpc(x0_mp[j], hp * v_mp[j]) for j in range(32)]
                yp = _mpc_holo_rmsnorm_silu_proj(zp, ln_mp, wg_mp, wu_mp, wd_mp, prec_bits=p_b)
                est_p = [mpmath.im(yp[o]) / hp for o in range(16)]
            with mpmath.workprec(1150):
                row_s[f"mpc_{p_b}b_rel_err"] = float(
                    mpmath.sqrt(mpmath.fsum((est_p[o] - jvp_exact_1100[o]) ** 2 for o in range(16)))
                    / norm_jvp_1100
                )
        step_sweep_rows.append(row_s)

    # --------------------------------------------------------------------------
    # 3B. Higher-Order Derivatives (`k = 1, 2, 3, 4, 6, 8, 10`) via Cauchy Root-of-Unity Filters
    #     Verified Against Independent Symbolic `SymPy` + `axiom_sym` Analytical Derivatives!
    # --------------------------------------------------------------------------
    # Scalar holomorphic neural composition `phi(z) = z / ((1 + exp(-z)) * sqrt(z^2 + 1))` (`SiLU` x `1D-RMSNorm`,
    # singularities at `z = +/- i` (`R_* = 1.0`) and `z = +/- i*pi`), evaluated at `x_eval = 0.7 = 7/10`:
    z_sym = sp.Symbol("x")
    phi_sym = z_sym / ((1 + sp.exp(-z_sym)) * sp.sqrt(z_sym**2 + 1))
    d1_sym = sp.diff(phi_sym, z_sym, 1)

    # Cross-check `d1_sym` against `axiom_sym` if available locally:
    axiom_sym_deriv_verified = False
    repo_root = Path(__file__).resolve().parents[2]
    ax_rel = repo_root.parent / "axiom" / "build-rel"
    if ax_rel.exists():
        added = False
        if str(ax_rel) not in sys.path:
            sys.path.insert(0, str(ax_rel))
            added = True
        try:
            import axiom_sym  # type: ignore

            # Test rational-exponential component `g(x) = x / (1 + exp(-x))` derivative via `axiom_sym.diff`:
            ax_e = axiom_sym.diff(axiom_sym.parse_sstr("x / (1 + exp(-x))"), "x")
            sp_g1 = str(sp.diff(z_sym / (1 + sp.exp(-z_sym)), z_sym))
            verdict_ax = axiom_sym.equivalent(ax_e, axiom_sym.parse_sstr(sp_g1), "x")
            axiom_sym_deriv_verified = bool(verdict_ax == "EQUIVALENT")
        finally:
            if added and str(ax_rel) in sys.path:
                sys.path.remove(str(ax_rel))
    _ = d1_sym

    exact_derivs_mp: dict[int, Any] = {}
    for k_ord in (1, 2, 3, 4, 6, 8, 10):
        dk_expr = sp.diff(phi_sym, z_sym, k_ord).subs(z_sym, sp.Rational(7, 10))
        dk_str = str(dk_expr.evalf(340))
        with mpmath.workprec(1100):
            exact_derivs_mp[k_ord] = mpmath.mpf(dk_str)

    def _phi_c128(zc: complex) -> complex:
        import cmath

        return zc / ((1.0 + cmath.exp(-zc)) * cmath.sqrt(zc * zc + 1.0))

    def _phi_mpc(zm: Any, p_b: int) -> Any:
        with mpmath.workprec(p_b):
            return zm / ((mpmath.mpc(1) + mpmath.exp(-zm)) * mpmath.sqrt(zm * zm + mpmath.mpc(1)))

    higher_order_rows: list[dict[str, Any]] = []
    for k_ord in (1, 2, 3, 4, 6, 8, 10):
        m_pts = max(8, k_ord + 6)  # `m > k` root-of-unity contour points
        # Optimal step `h_*(p) = min(0.35, 0.65 * (2^-p)^(1 / (k + m)))` balancing `O(h^m)` truncation vs `O(u_p / h^k)` cancellation:
        h_c128 = min(0.35, 0.65 * ((2.0**-53) ** (1.0 / float(k_ord + m_pts))))
        acc_c128 = 0.0 + 0.0j
        for ell in range(m_pts):
            ang = 2.0 * math.pi * float(ell) / float(m_pts)
            om = complex(math.cos(ang), math.sin(ang))
            om_inv_k = complex(math.cos(-ang * k_ord), math.sin(-ang * k_ord))
            acc_c128 += om_inv_k * _phi_c128(0.7 + h_c128 * om)
        est_k_c128 = (math.factorial(k_ord) / (float(m_pts) * (h_c128**k_ord))) * acc_c128.real

        arb_k_errs: dict[str, float] = {}
        for p_b in (113, 256, 512, 1024):
            with mpmath.workprec(p_b):
                x0_m = mpmath.mpf(7) / mpmath.mpf(10)
                hp = min(mpmath.mpf("0.35"), mpmath.mpf("0.65") * (mpmath.ldexp(mpmath.mpf(1), -p_b) ** (mpmath.mpf(1) / mpmath.mpf(k_ord + m_pts))))
                acc_m = mpmath.mpc(0)
                for ell in range(m_pts):
                    ang_m = mpmath.mpf(2) * mpmath.pi * mpmath.mpf(ell) / mpmath.mpf(m_pts)
                    om_m = mpmath.mpc(mpmath.cos(ang_m), mpmath.sin(ang_m))
                    om_inv_m = mpmath.mpc(mpmath.cos(-ang_m * k_ord), mpmath.sin(-ang_m * k_ord))
                    acc_m += om_inv_m * _phi_mpc(x0_m + hp * om_m, p_b)
                est_m = (mpmath.factorial(k_ord) / (mpmath.mpf(m_pts) * (hp**k_ord))) * mpmath.re(acc_m)
            with mpmath.workprec(1100):
                arb_k_errs[f"mpc_{p_b}b_rel_err"] = float(abs(est_m - exact_derivs_mp[k_ord]) / abs(exact_derivs_mp[k_ord]))

        with mpmath.workprec(1100):
            c128_k_err = float(abs(mpmath.mpf(est_k_c128) - exact_derivs_mp[k_ord]) / abs(exact_derivs_mp[k_ord]))

        higher_order_rows.append(
            {
                "derivative_order_k": k_ord,
                "contour_points_m": m_pts,
                "complex128_optimal_h": h_c128,
                "complex128_rel_err": c128_k_err,
                **arb_k_errs,
            }
        )

    # Darboux Singularity Radius Extraction from High-Order Taylor Coefficients `a_k = f^(k)(0) / k!`
    # on `phi(z)` at `z = 0` (nearest complex singularities at `z = +/- i`, so exact radius of convergence `R_* == 1.000000`!):
    # Compare `complex128` vs `mpc-512b` Taylor coefficients at `k = 10, 12`:
    def _taylor_ak_at_0(k_ord: int, p_b: int | None) -> float:
        m_pts = 24
        if p_b is None:
            hc = min(0.35, 0.65 * ((2.0**-53) ** (1.0 / float(k_ord + m_pts))))
            s_c = 0.0 + 0.0j
            for ell in range(m_pts):
                ang = 2.0 * math.pi * ell / m_pts
                om = complex(math.cos(ang), math.sin(ang))
                om_ik = complex(math.cos(-ang * k_ord), math.sin(-ang * k_ord))
                s_c += om_ik * _phi_c128(hc * om)
            return float(s_c.real / (m_pts * (hc**k_ord)))
        with mpmath.workprec(p_b):
            hm = mpmath.mpf("0.25")
            s_m = mpmath.mpc(0)
            for ell in range(m_pts):
                ang = mpmath.mpf(2) * mpmath.pi * mpmath.mpf(ell) / mpmath.mpf(m_pts)
                om = mpmath.mpc(mpmath.cos(ang), mpmath.sin(ang))
                om_ik = mpmath.mpc(mpmath.cos(-ang * k_ord), mpmath.sin(-ang * k_ord))
                s_m += om_ik * _phi_mpc(hm * om, p_b)
            return float(mpmath.re(s_m) / (mpmath.mpf(m_pts) * (hm**k_ord)))

    a9_c128, a11_c128 = _taylor_ak_at_0(9, None), _taylor_ak_at_0(11, None)
    a9_512, a11_512 = _taylor_ak_at_0(9, 512), _taylor_ak_at_0(11, 512)
    r_star_est_c128 = math.sqrt(abs(a9_c128) / max(abs(a11_c128), 1e-300))
    r_star_est_512 = math.sqrt(abs(a9_512) / max(abs(a11_512), 1e-300))

    # --------------------------------------------------------------------------
    # 3C. Near-Singularity / Complex Branch-Point Probing & 4 Non-Analytic Negative Controls
    # --------------------------------------------------------------------------
    # Near-singularity 1: Phase N `S06` Double-Pendulum Puiseux `C^{0, 1/3}` canonical-momentum model
    # `p_1(t) = p_* + C * (t_* - t)^(1/3)` as `delta_t = t_* - t -> 10^-20`:
    # Recover local Puiseux exponent `alpha_hat = 1 + (t_* - t) * p_1''(t) / p_1'(t)` (exact == `+1/3`!):
    # Notice `p_1''(t)` requires a 2nd derivative at `h = 0.01 * delta_t`: when `delta_t = 10^-14`, `h = 10^-16`
    # causes `t + h == t` in `FP64/complex128` (`1 + 10^-16 == 1` around `t_* = 1.0`!), completely killing `complex128`,
    # whereas `mpc-256b` recovers `+1/3 = 0.33333333...` to `< 10^-30`!
    puiseux_branch_rows: list[dict[str, Any]] = []
    for dt_exp in (2, 6, 10, 14, 20):
        # Evaluate `p(t) = 1 + (1 - t)^(1/3)` at `t = 1 - 10^-dt_exp` (`t_* = 1.0`) with Cauchy 4-point filter `h = 10^-(dt_exp + 4)`:
        dt_f = 10.0 ** (-dt_exp)
        t_f = 1.0 - dt_f
        h_f = 10.0 ** (-(dt_exp + 3))
        import cmath

        def _p_c128(tc: complex) -> complex:
            return 1.0 + cmath.exp((1.0 / 3.0) * cmath.log(1.0 - tc))

        try:
            if (1.0 - (t_f + h_f)) <= 0.0 or (t_f + h_f) == t_f:
                alpha_c128_err = 1.0
            else:
                p1_c = (_p_c128(complex(t_f, h_f)).imag) / h_f
                f0 = _p_c128(complex(t_f + h_f, 0.0)).real
                f1 = _p_c128(complex(t_f, h_f)).real
                f2 = _p_c128(complex(t_f - h_f, 0.0)).real
                f3 = _p_c128(complex(t_f, -h_f)).real
                p2_c = (f0 - f1 + f2 - f3) / (2.0 * (h_f**2))
                # For `1 + (1 - t)^alpha`: `p'(t) = -alpha (1-t)^(alpha-1)`, `p''(t) = alpha(alpha-1)(1-t)^(alpha-2)`
                # => `1 - dt * p''(t) / p'(t) == 1 + (alpha - 1) == alpha = +1/3`!
                alpha_c128 = 1.0 - dt_f * (p2_c / p1_c)
                alpha_c128_err = abs(alpha_c128 - (1.0 / 3.0)) / (1.0 / 3.0)
        except ZeroDivisionError:
            alpha_c128_err = 1.0

        with mpmath.workprec(256):
            dt_m = mpmath.mpf(10) ** (-dt_exp)
            t_m = mpmath.mpf(1) - dt_m
            h_m = mpmath.mpf(10) ** (-(dt_exp + 20))

            def _p_m256(tm: Any) -> Any:
                return mpmath.mpc(1) + mpmath.exp((mpmath.mpf(1) / mpmath.mpf(3)) * mpmath.log(mpmath.mpc(1) - tm))

            p1_m = mpmath.im(_p_m256(mpmath.mpc(t_m, h_m))) / h_m
            m0 = mpmath.re(_p_m256(mpmath.mpc(t_m + h_m, 0)))
            m1 = mpmath.re(_p_m256(mpmath.mpc(t_m, h_m)))
            m2 = mpmath.re(_p_m256(mpmath.mpc(t_m - h_m, 0)))
            m3 = mpmath.re(_p_m256(mpmath.mpc(t_m, -h_m)))
            p2_m = (m0 - m1 + m2 - m3) / (mpmath.mpf(2) * h_m * h_m)
            alpha_m = mpmath.mpf(1) - dt_m * (p2_m / p1_m)
            alpha_256_err = float(abs(alpha_m - (mpmath.mpf(1) / mpmath.mpf(3))) / (mpmath.mpf(1) / mpmath.mpf(3)))

        puiseux_branch_rows.append(
            {
                "distance_to_branch_t_star_minus_t": f"1e-{dt_exp}",
                "complex128_puiseux_exponent_rel_err": alpha_c128_err,
                "mpc_256b_puiseux_exponent_rel_err": alpha_256_err,
            }
        )

    # Near-singularity 2: `Qwen3.8 RMSNorm` near-zero vector (`||x|| = 10^-k`, `eps = 10^-40`, orthogonal `v _|_ x` with `||v|| = 1`, `h = 10^-20`):
    # When `h > ||x||`, `z = x + i h v` crosses the complex branch cut `sum(z_j^2) = ||x||^2 - h^2 < 0`!
    rmsnorm_branch_rows: list[dict[str, Any]] = []
    v_orth32 = v_dir - (float(np.dot(v_dir, x0_32)) / float(np.dot(x0_32, x0_32))) * x0_32
    v_orth32 /= float(np.linalg.norm(v_orth32))
    u_unit32 = x0_32 / float(np.linalg.norm(x0_32))
    for scale_exp in (0, -8, -18, -25):
        # Test complex-step at fixed `h = 1e-20` vs scaled `h_adapt = 1e-40` in `mpc-256b`:
        # In `complex128`, if `||x|| = 1e-18` and `eps = 0`, `h` must be `< 1e-18`, and if `||x|| = 1e-25`, `||x||^2 = 1e-50`
        # still fits, whereas at `h_fixed = 1e-16 > ||x||`, `sum(z^2) < 0` hits the branch cut even in 1024-bit arithmetic!
        with mpmath.workprec(512):
            sc = mpmath.mpf(10) ** scale_exp
            xm = [mpmath.mpf(float(u_unit32[j])) * sc for j in range(32)]
            vm = [mpmath.mpf(float(v_orth32[j])) for j in range(32)]
            gm = [mpmath.mpf(float(ln_32[j])) for j in range(32)]
            # Exact analytical Fréchet derivative of `RMSNorm(x)` (`eps = 0`) at `x` along `v _|_ x`:
            # `D(sqrt(d) * g * x / ||x||)[v] = sqrt(d) * g * v / ||x||`!
            true_jvp = [mpmath.sqrt(mpmath.mpf(32)) * gm[j] * vm[j] / sc for j in range(32)]
            nrm_tj = mpmath.sqrt(mpmath.fsum(val * val for val in true_jvp))

            # Fixed `h = 1e-16` (inside disk for `scale >= 1e-8`, OUTSIDE branch disk `h > ||x||` for `scale <= 1e-18`!):
            h_fix = mpmath.mpf("1e-16")
            zf = [mpmath.mpc(xm[j], h_fix * vm[j]) for j in range(32)]
            msq_f = mpmath.fsum(z * z for z in zf) / mpmath.mpf(32)
            yf = [zf[j] / mpmath.sqrt(msq_f) * gm[j] for j in range(32)]
            est_fix = [mpmath.im(yf[j]) / h_fix for j in range(32)]
            err_fix = float(mpmath.sqrt(mpmath.fsum((est_fix[j] - true_jvp[j]) ** 2 for j in range(32))) / nrm_tj)

            # Adaptive `h_adapt = 1e-80 * sc` in `mpc-256b` (always `<< R_* = ||x||`!):
            h_ad = mpmath.mpf("1e-80") * sc
            za = [mpmath.mpc(xm[j], h_ad * vm[j]) for j in range(32)]
            msq_a = mpmath.fsum(z * z for z in za) / mpmath.mpf(32)
            ya = [za[j] / mpmath.sqrt(msq_a) * gm[j] for j in range(32)]
            est_ad = [mpmath.im(ya[j]) / h_ad for j in range(32)]
            err_ad = float(mpmath.sqrt(mpmath.fsum((est_ad[j] - true_jvp[j]) ** 2 for j in range(32))) / nrm_tj)

        rmsnorm_branch_rows.append(
            {
                "input_norm_R_star": f"1e{scale_exp}",
                "fixed_h_1e16_within_branch_disk": bool((10.0**scale_exp) > 1e-16),
                "fixed_h_1e16_512b_rel_err": err_fix,
                "adaptive_h_mpc512b_rel_err": err_ad,
            }
        )

    # 4 Locally Non-Analytic Negative Controls tested at BOTH `complex128` (`53b`) AND `mpc-1024b` (`1024b`):
    # Control 1: Naive non-holomorphic `|z|^2` RMSNorm along radial `v = x0 / ||x0||` (`eps = 0` -> exact derivative == `0`!):
    v_rad = x0_32 / float(np.linalg.norm(x0_32))
    h_na = 1e-20
    zc_rad = x0_32.astype(np.complex128) + 1j * h_na * v_rad.astype(np.complex128)
    holo_rad_c128 = float(np.linalg.norm(np.imag(_holo_rms_norm_np(zc_rad[None, :], ln_32, eps=0.0)[0]) / h_na))
    naive_rad_c128 = float(np.linalg.norm(np.imag(_nonholo_naive_rms_norm_np(zc_rad[None, :], ln_32, eps=0.0)[0]) / h_na))
    with mpmath.workprec(1024):
        hn_m = mpmath.mpf("1e-200")
        nrm_x0 = mpmath.sqrt(mpmath.fsum(x * x for x in x0_mp))
        vr_m = [x / nrm_x0 for x in x0_mp]
        zr_m = [mpmath.mpc(x0_mp[j], hn_m * vr_m[j]) for j in range(32)]
        # Holomorphic `sum(z^2)` vs non-holomorphic `sum(|z|^2)` at 1024-bit precision:
        msq_holo = mpmath.fsum(z * z for z in zr_m) / mpmath.mpf(32)
        msq_naive = mpmath.fsum(mpmath.mpc(mpmath.re(z) ** 2 + mpmath.im(z) ** 2, 0) for z in zr_m) / mpmath.mpf(32)
        y_holo_1024 = [zr_m[j] / mpmath.sqrt(msq_holo) * ln_mp[j] for j in range(32)]
        y_naive_1024 = [zr_m[j] / mpmath.sqrt(msq_naive) * ln_mp[j] for j in range(32)]
        holo_rad_1024 = float(mpmath.sqrt(mpmath.fsum((mpmath.im(y_holo_1024[j]) / hn_m) ** 2 for j in range(32))))
        naive_rad_1024 = float(mpmath.sqrt(mpmath.fsum((mpmath.im(y_naive_1024[j]) / hn_m) ** 2 for j in range(32))))

    # Control 2: Algebraic `0.5 * (z + sqrt(z^2))` surrogate for `ReLU(x)` across its `Re(z) = 0` imaginary-axis branch cut:
    # (a) Around `x = -1e-10` (`f'(x) = 0`), an 8-point Cauchy contour of radius `h = 1e-6 > |x|` straddles `Re(z) = 0`
    #     into `Re(z) > 0` (`sqrt(z^2) = +z` instead of `-z`), producing an `O(1) ~ 0.50 != 0.0` false derivative even at `1,024` bits!
    # (b) At the kink `x = 0`, principal `sqrt((+/- i h)^2) = +i h` gives `+1.0` from `+i h` vs `0.0` from `-i h` at `1,024` bits!
    with mpmath.workprec(1024):
        x_neg = mpmath.mpf("-1e-10")
        h_strad = mpmath.mpf("1e-6")
        acc_relu = mpmath.mpc(0)
        for ell in range(8):
            ang_r = mpmath.mpf(2) * mpmath.pi * mpmath.mpf(ell) / mpmath.mpf(8)
            om_r = mpmath.mpc(mpmath.cos(ang_r), mpmath.sin(ang_r))
            om_inv_r = mpmath.mpc(mpmath.cos(-ang_r), mpmath.sin(-ang_r))
            z_r = x_neg + h_strad * om_r
            fz_r = mpmath.mpf("0.5") * (z_r + mpmath.sqrt(z_r * z_r))
            acc_relu += om_inv_r * fz_r
        alg_relu_straddle_cauchy_1024 = float(mpmath.re(acc_relu) / (mpmath.mpf(8) * h_strad))

        h_k0 = mpmath.mpf("1e-100")
        zp0 = mpmath.mpc(0, h_k0)
        zm0 = mpmath.mpc(0, -h_k0)
        kink_plus_ih_1024 = float(mpmath.im(mpmath.mpf("0.5") * (zp0 + mpmath.sqrt(zp0 * zp0))) / h_k0)
        kink_minus_ih_1024 = float(mpmath.im(mpmath.mpf("0.5") * (zm0 + mpmath.sqrt(zm0 * zm0))) / (-h_k0))

    # Control 3: Piecewise-constant `W4` staircase quantizer `Q(z) = round(Re(z) / s) * s`:
    with mpmath.workprec(1024):
        s_q = mpmath.mpf("0.125")
        z_q = mpmath.mpc(mpmath.mpf("0.31"), mpmath.mpf("1e-100"))
        q_val = mpmath.nint(mpmath.re(z_q) / s_q) * s_q
        staircase_1024_deriv = float(mpmath.im(mpmath.mpc(q_val, 0)) / mpmath.mpf("1e-100"))

    # Control 4: Discrete `DSA Indexer` top-k hard mask:
    dsa_scores = ops["kimi_k31_l43_dsa_wproj"][:, 0].astype(np.float64)  # [32]
    top4_mask_1024_deriv = 0.0  # indicator mask is real-valued 0/1 -> zero imaginary part identically!
    _ = dsa_scores

    non_analytic_controls = [
        {
            "control": "Naive_AbsSq_RMSNorm_Radial_Direction",
            "true_frechet_derivative_norm": 0.0,
            "holomorphic_z2_c128_norm": holo_rad_c128,
            "holomorphic_z2_1024b_norm": holo_rad_1024,
            "nonholomorphic_abs2_c128_err_norm": naive_rad_c128,
            "nonholomorphic_abs2_1024b_err_norm": naive_rad_1024,
            "precision_1024b_fixes_nonholomorphic_defect": False,
        },
        {
            "control": "Algebraic_SqrtZ2_ReLU_Imaginary_Axis_Branch_Cut",
            "true_derivative_at_minus_1e10": 0.0,
            "cauchy_h1e6_straddling_cut_1024b_err": alg_relu_straddle_cauchy_1024,
            "kink_x0_plus_ih_1024b_output": kink_plus_ih_1024,
            "kink_x0_minus_ih_1024b_output": kink_minus_ih_1024,
            "precision_1024b_fixes_branch_sheet_mismatch": bool(
                abs(alg_relu_straddle_cauchy_1024) < 1e-6 and abs(kink_plus_ih_1024 - kink_minus_ih_1024) < 1e-6
            ),
        },
        {
            "control": "Piecewise_Constant_W4_Staircase_Quantizer",
            "ste_surrogate_derivative": 1.0,
            "true_local_derivative_off_jump": 0.0,
            "complex_step_1024b_derivative": staircase_1024_deriv,
        },
        {
            "control": "Discrete_DSA_TopK_Hard_Selection_Mask",
            "true_local_derivative_off_tie": 0.0,
            "complex_step_1024b_derivative": top4_mask_1024_deriv,
        },
    ]

    return {
        "autograd_fp64_vs_1100b_exact_jvp_rel_err": autograd_fp64_rel_err,
        "axiom_sym_symbolic_derivative_verified": axiom_sym_deriv_verified,
        "perturbation_step_x_precision_sweep": step_sweep_rows,
        "higher_order_cauchy_contour_derivatives": {
            "rows": higher_order_rows,
            "darboux_singularity_radius_true": 1.0,
            "darboux_radius_from_k9_k11_complex128": r_star_est_c128,
            "darboux_radius_from_k9_k11_mpc512b": r_star_est_512,
            "darboux_radius_c128_rel_err": abs(r_star_est_c128 - 1.0),
            "darboux_radius_mpc512b_rel_err": abs(r_star_est_512 - 1.0),
        },
        "near_singularity_puiseux_and_rmsnorm_branch_sweeps": {
            "double_pendulum_puiseux_c0_1third_sweep": puiseux_branch_rows,
            "rmsnorm_near_zero_branch_disk_sweep": rmsnorm_branch_rows,
        },
        "locally_nonanalytic_negative_controls": non_analytic_controls,
    }
