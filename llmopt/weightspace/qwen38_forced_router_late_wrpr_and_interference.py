r"""Phase M `§§3.4, 3.5, 8, 9, 10`:
Strictly read-only multi-layer qualification on retained local `Qwen3.8-27B` artifacts
(`~/qwen_vendor_shards/1d4bf0f2/model-{00007,00018}-of-00018.safetensors`,
`~/qwen_whole0t/C/` all 64 layers `0..63`, `logs/qwen_layer_restore/dump/`,
`logs/qwen_head_restore/dump/`, `logs/qwenteacher_v2/teacher_manifest.json` —
`0` production modifications, `0` downloads, `0` `/Volumes/` symlinks touched,
`0` host-path strings in receipts):

  1. `SENSITIVITY-ROUTER-FORCED-PROBE-ATLAS-1` (`§8` & `§3.4`):
     - Reconstructs Shard-18's complete architectural `mtp.fc(concat(pre_fc_norm_emb(e_{t+1}),
       pre_fc_norm_hid(h_t)))` pre-fusion path strictly respecting per-context sequence boundaries
       (`92` intra-prefix pairs + `355` corpus pairs), self-certifying concatenation order and norm
       offset conventions against `tok_{t+2}` prediction through `mtp.norm -> lm_head`, and compares
       native pre-fused MTP sensitivity against Phase L's raw `h_63` bypass.
     - Runs offline **forced-VJP counterfactuals** across `14` boundaries including all previously
       abstaining GDN and SwiGLU sub-operators (`Vendor L21 SwiGLU, L22 GDN, L22 SwiGLU` +
       `Arm C L24 GDN, L25 SwiGLU, L50 Late-GDN, L58 Late-SwiGLU`) alongside mid/late Full-Attention
       (`Vendor L23, Native-PreFused MTP0` + `Arm C L27, L31, L51, L59, L63`), exposing exact
       integer-DP vs marginal-greedy provenance metadata.
     - Benchmarks `7` router gates on strictly disjoint `calibration (prefix0..2)` -> `router-fit
       (prefix3..5)` -> `held-out corpus (356 tok)` splits, charging 100% of forward (`Tier-1`) and
       backward (`Tier-2`) diagnostic wall times.

  2. `QWEN38-LATE-ATTN-WRPR-READONLY-1` (`§9` — Banked Study Authorized):
     - Re-verifies Vendor BF16 `L23 v_proj` (`2,703,381 B` 4b vs `2,900,119 B` `WRPR\x01` vs
       `3,358,741 B` 5b) and evaluates cold `WRPR\x01` & joint `WRPR\x02` across the entire late
       Full-Attention weight-KL peak band **`L51, L55, L59, L63`** (`WHOLE-0T` Arm C causally
       propagated activations, provenance explicitly labeled) plus Vendor BF16 `mtp.layers.0 v_proj`
       under native `mtp.fc` inputs.
     - Sweeps rank `r in {8, 16, 32, 64}`, factor precision `b_UV in {4, 8, 16}`, calibration size
       `N_cal in {14, 52, 98}`, Tikhonov damping `lambda`, factorized `y = W_q x + (x V^T) U^T` vs
       rematerialized `(W_q + U V) x` runtime memory traffic/latency, and **end-to-end downstream
       `L59 .. L63 -> final_norm -> Vendor Shard-18 lm_head` next-token logit `KL(P_ref || P_quant)`
       and top-1 agreement**.

  3. `MULTILAYER-RESIDUAL-INTERFERENCE-0` (`§10` & `§3.5`):
     - Implements **Two-Sided Golub-Kahan Block Lanczos Bidiagonalization** (`S = 10` Lanczos steps,
       block `b = 8` -> `80`-D left & right Krylov subspaces) certifying **BOTH** forward
       `||J v_k - sigma_k u_k|| / sigma_k` and adjoint `||J^T u_k - sigma_k v_k|| / sigma_k`
       residuals across homogeneous all-Arm-C chains (`L58..L63` late chain & `L22..L27` all-Arm-C),
       multiple contexts (`prefix0, prefix2, prefix4`), and early/mid/final token positions.
     - Decomposes simultaneous 5-layer quantization drift across `L59..L63` into individual
       transported energies + pairwise cross-layer constructive/destructive interference + nonlinear
       remainder across bit-width & perturbation-amplitude sweeps (`cal` vs `OOD corpus`).
     - Compares `5` multi-layer repair/budget strategies (`Independent Uniform`, `Independent Local
       SVD`, `Sequential Layer-by-Layer Compensation`, `Downstream-Pullback Joint Budget`, and
       `Shared-Right-Subspace Multi-Layer Basis Repair`) under a fixed total serialized byte budget.
"""

from __future__ import annotations

import json
import math
import os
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
from llmopt.weightspace.functional_quotient_bounds_and_lean_m import (
    solve_discrete_bit_allocation_with_provenance,
)
from llmopt.weightspace.kl_chain_policy_and_joint_rank import (
    cold_unpack_wrpr_v2_container,
    pack_wrpr_v2_container,
)
from llmopt.weightspace.kl_puiseux_and_lean_l import (
    compute_sensitivity_kl_diagnostics,
)
from llmopt.weightspace.qwen38_multilayer_transport_and_holo_atlas import (
    FULL_ATTN_LAYERS,
    _build_semantic_slices_generic,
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

V_LIVE = 248077


# ==============================================================================
# Helper: Two-Sided Golub-Kahan Block Lanczos Bidiagonalization (`§10` & `§3.5`)
# ==============================================================================


def two_sided_golub_kahan_block_svd(
    batch_jvp_fn: Any,
    batch_vjp_fn: Any,
    dim: int,
    k_top: int = 6,
    block_b: int = 8,
    n_steps: int = 10,
    seed: int = 20261212,
) -> dict[str, Any]:
    """Two-Sided Golub-Kahan Block Lanczos Bidiagonalization building `m = n_steps * block_b`
    orthonormal left & right Krylov bases `(Q_U, Q_V)` with two-pass full Gram-Schmidt
    reorthogonalization, then verifying BOTH forward `||J v_i - sigma_i u_i|| / sigma_i` AND
    adjoint `||J^T u_i - sigma_i v_i|| / sigma_i` residuals by fresh operator evaluations!"""
    rng = np.random.default_rng(seed)
    v1, _ = np.linalg.qr(rng.standard_normal((dim, block_b)))
    v_blocks: list[np.ndarray] = [v1]
    u_blocks: list[np.ndarray] = []
    jv_blocks: list[np.ndarray] = []

    def _orth_against(cand: np.ndarray, basis_list: list[np.ndarray]) -> np.ndarray:
        out = cand.copy()
        if basis_list:
            b_all = np.hstack(basis_list)
            # Two-pass classical Gram-Schmidt (Kahan "twice is enough") for machine-precision orthogonality:
            out -= b_all @ (b_all.T @ out)
            out -= b_all @ (b_all.T @ out)
        q_new, r_new = np.linalg.qr(out)
        # Re-randomize any numerically deflated column cleanly:
        diag_r = np.abs(np.diag(r_new))
        if np.any(diag_r < 1e-13):
            for col_i in np.where(diag_r < 1e-13)[0]:
                r_vec = rng.standard_normal((dim, 1))
                if basis_list:
                    b_all = np.hstack(basis_list + [q_new[:, :col_i]])
                    r_vec -= b_all @ (b_all.T @ r_vec)
                    r_vec -= b_all @ (b_all.T @ r_vec)
                q_new[:, col_i] = (r_vec[:, 0] / max(float(np.linalg.norm(r_vec)), 1e-30))
        return q_new

    for step in range(n_steps):
        v_cur = v_blocks[-1]
        w_cur = batch_jvp_fn(v_cur)  # [dim, b]
        jv_blocks.append(w_cur)
        u_cur = _orth_against(w_cur, u_blocks)
        u_blocks.append(u_cur)

        if step + 1 < n_steps:
            z_cur = batch_vjp_fn(u_cur)  # [dim, b]
            v_next = _orth_against(z_cur, v_blocks)
            v_blocks.append(v_next)

    q_u = np.hstack(u_blocks)  # [dim, m]
    q_v = np.hstack(v_blocks)  # [dim, m]
    jv_all = np.hstack(jv_blocks)  # J @ Q_V [dim, m], zero extra JVP calls!
    b_proj = q_u.T @ jv_all  # [m, m]
    u_sm, s_sm, vt_sm = np.linalg.svd(b_proj, full_matrices=False)

    u_top = q_u @ u_sm[:, :k_top]
    v_top = q_v @ vt_sm[:k_top, :].T
    sig_top = s_sm[:k_top]

    # Fresh independent two-sided residual verification:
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
    u_orth = float(np.linalg.norm(u_top.T @ u_top - np.eye(k_top), ord="fro"))
    v_orth = float(np.linalg.norm(v_top.T @ v_top - np.eye(k_top), ord="fro"))
    desc = bool(all(sig_top[i] >= sig_top[i + 1] - 1e-13 for i in range(k_top - 1)))

    return {
        "krylov_subspace_dim": int(q_u.shape[1]),
        "singular_values": [float(x) for x in sig_top],
        "strictly_descending": desc,
        "per_mode_rel_forward_residuals": [round(x, 12) for x in fwd_res],
        "per_mode_rel_adjoint_residuals": [round(x, 12) for x in adj_res],
        "max_rel_forward_residual": float(max(fwd_res)),
        "max_rel_adjoint_residual": float(max(adj_res)),
        "left_orthonormality_frob_err": u_orth,
        "right_orthonormality_frob_err": v_orth,
        "U": u_top,
        "V": v_top,
    }


def _chunked_lm_head_logits_fp32(
    h_normed: torch.Tensor,
    lm_head_bf16: torch.Tensor,
    v_live: int = V_LIVE,
    chunk_rows: int = 32768,
) -> torch.Tensor:
    """Compute exact `h_normed @ lm_head[:v_live].T` in `float32` (`[N_tok, v_live]`) by streaming
    `32,768`-row BF16->FP32 chunks so peak extra memory stays `< 700 MB`."""
    h32 = h_normed.to(torch.float32)
    n_tok = int(h32.shape[0])
    out = torch.empty((n_tok, v_live), dtype=torch.float32)
    for v0 in range(0, v_live, chunk_rows):
        v1 = min(v0 + chunk_rows, v_live)
        w_chunk = lm_head_bf16[v0:v1].to(torch.float32)
        out[:, v0:v1] = h32 @ w_chunk.T
    return out


def _logit_kl_and_top1_agreement(logits_ref: torch.Tensor, logits_cand: torch.Tensor) -> dict[str, float]:
    """Compute exact mean/max `KL(P_ref || P_cand)` in nats and top-1 argmax agreement."""
    logp_ref = F.log_softmax(logits_ref, dim=-1)
    logp_cand = F.log_softmax(logits_cand, dim=-1)
    p_ref = torch.exp(logp_ref)
    kl_per_tok = torch.sum(p_ref * (logp_ref - logp_cand), dim=-1)
    top1_agree = float((logits_ref.argmax(dim=-1) == logits_cand.argmax(dim=-1)).to(torch.float32).mean().item())
    return {
        "mean_kl_nats": float(kl_per_tok.mean().item()),
        "p95_kl_nats": float(torch.quantile(kl_per_tok, 0.95).item()),
        "max_kl_nats": float(kl_per_tok.max().item()),
        "top1_argmax_agreement": top1_agree,
    }


def _forward_standalone_swiglu(
    x_seq: torch.Tensor,
    meta: dict[str, Any],
    pm: dict[str, torch.Tensor],
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    dt = x_seq.dtype
    u_mlp = _rms_norm_pt(x_seq, meta["ln_post"].to(dt))
    pre_down = F.silu(u_mlp @ pm["mlp.gate_proj"].to(dt).T) * (u_mlp @ pm["mlp.up_proj"].to(dt).T)
    y_mlp = pre_down @ pm["mlp.down_proj"].to(dt).T
    return y_mlp, {"u_mlp": u_mlp, "pre_down": pre_down}


# ==============================================================================
# Main Suite 3 Runner
# ==============================================================================


def run_qwen38_forced_router_late_wrpr_and_interference_suite(repo_root: Path) -> dict[str, Any]:
    """Execute Phase M Suite 3 strictly read-only on local retained Qwen3.8-27B artifacts."""
    from safetensors import safe_open

    home = Path.home()
    vendor_dir = Path(os.environ.get("QWEN_VENDOR_SHARDS_DIR", str(home / "qwen_vendor_shards" / "1d4bf0f2")))
    armc_dir = Path(os.environ.get("QWEN_WHOLE0T_ARM_C_DIR", str(home / "qwen_whole0t" / "C")))
    shard7_path = vendor_dir / "model-00007-of-00018.safetensors"
    shard18_path = vendor_dir / "model-00018-of-00018.safetensors"
    dump_layer = repo_root / "logs" / "qwen_layer_restore" / "dump"
    dump_head = repo_root / "logs" / "qwen_head_restore" / "dump"
    tman_path = repo_root / "logs" / "qwenteacher_v2" / "teacher_manifest.json"

    if not (shard7_path.exists() and shard18_path.exists() and (armc_dir / "manifest.json").exists()):
        raise RuntimeError("Required local Qwen3.8 retained shards not present.")

    arm_c = _ReadOnlyArmCReader(armc_dir)
    tman = json.loads(tman_path.read_text(encoding="utf-8"))
    corpus_tok_ids = [int(t) for t in tman["records"]["corpus"]["tokens"]]  # len 356
    prefix_tok_lists = [[int(t) for t in p] for p in tman["records"]["prefixes"]["tokens"]]  # 6 lists, sum 98

    # Load Vendor Shard 7 (`L21` MLP, `L22` GDN, `L23` Full-Attn):
    with safe_open(str(shard7_path), framework="pt", device="cpu") as f7:
        p21 = "model.language_model.layers.21"
        v21_mlp_meta = {
            "kind": "swiglu_standalone",
            "ln_post": 1.0 + f7.get_tensor(f"{p21}.post_attention_layernorm.weight").to(torch.float32),
            "weights": {
                "mlp.gate_proj": f7.get_tensor(f"{p21}.mlp.gate_proj.weight").to(torch.float32),
                "mlp.up_proj": f7.get_tensor(f"{p21}.mlp.up_proj.weight").to(torch.float32),
                "mlp.down_proj": f7.get_tensor(f"{p21}.mlp.down_proj.weight").to(torch.float32),
            },
        }
        p22 = "model.language_model.layers.22"
        v22_meta = {
            "kind": "gdn",
            "ln_in": 1.0 + f7.get_tensor(f"{p22}.input_layernorm.weight").to(torch.float32),
            "ln_post": 1.0 + f7.get_tensor(f"{p22}.post_attention_layernorm.weight").to(torch.float32),
            "conv1d": f7.get_tensor(f"{p22}.linear_attn.conv1d.weight").to(torch.float32),
            "dt_bias": f7.get_tensor(f"{p22}.linear_attn.dt_bias").to(torch.float32),
            "A_log": f7.get_tensor(f"{p22}.linear_attn.A_log").to(torch.float32),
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
        v23_meta = {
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

    # Load Vendor Shard 18 (`lm_head` kept in compact BF16 + complete `mtp.*` pre-fusion & layer 0):
    with safe_open(str(shard18_path), framework="pt", device="cpu") as f18:
        lm_head_bf16 = f18.get_tensor("lm_head.weight")  # BF16 [248320, 5120]
        raw_pre_emb = f18.get_tensor("mtp.pre_fc_norm_embedding.weight").to(torch.float32)
        raw_pre_hid = f18.get_tensor("mtp.pre_fc_norm_hidden.weight").to(torch.float32)
        raw_mtp_norm = f18.get_tensor("mtp.norm.weight").to(torch.float32)
        mtp_fc_w = f18.get_tensor("mtp.fc.weight").to(torch.float32)  # [5120, 10240]
        pmtp = "mtp.layers.0"
        vmtp_meta = {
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

    # Load all 7 real local activation contexts (`454` tokens):
    ctx_names = ["corpus", "prefix0", "prefix1", "prefix2", "prefix3", "prefix4", "prefix5"]
    cal_ctxs = ["prefix0", "prefix1", "prefix2"]
    eval46_ctxs = ["prefix3", "prefix4", "prefix5"]
    captures: dict[str, dict[str, torch.Tensor]] = {}
    for ctx in ctx_names:
        captures[ctx] = {
            "in22": torch.from_numpy(np.load(dump_layer / f"capture_{ctx}_in22.npy").astype(np.float32))[None, :, :],
            "cap_out22": torch.from_numpy(np.load(dump_layer / f"capture_{ctx}_out22.npy").astype(np.float32))[
                None, :, :
            ],
            "armc_orc23": torch.from_numpy(np.load(dump_layer / f"oracle_mlx_armc_{ctx}_out23.npy").astype(np.float32))[
                None, :, :
            ],
        }

    # ==========================================================================
    # Streaming Causal Propagation Across Arm C `L24 .. L63` + `final_norm`
    # ==========================================================================
    t_prop0 = time.perf_counter()
    retain_layers = {22, 23, 24, 25, 26, 27, 31, 50, 51, 55, 58, 59, 60, 61, 62, 63}
    retained_armc: dict[int, dict[str, Any]] = {
        22: _load_gdn_layer_dict_armc(arm_c, 22),
        23: _load_attn_layer_dict_armc(arm_c, 23),
    }
    saved_inputs: dict[int, dict[str, torch.Tensor]] = {24: {c: captures[c]["armc_orc23"] for c in ctx_names}}
    cur_acts: dict[str, torch.Tensor] = {c: captures[c]["armc_orc23"] for c in ctx_names}

    with torch.no_grad():
        for lyr in range(24, 64):
            ld = (
                _load_attn_layer_dict_armc(arm_c, lyr)
                if lyr in FULL_ATTN_LAYERS
                else _load_gdn_layer_dict_armc(arm_c, lyr)
            )
            if lyr in retain_layers:
                retained_armc[lyr] = ld
                saved_inputs[lyr] = {c: cur_acts[c] for c in ctx_names}
            fn = _forward_attn_layer if ld["kind"] == "attn" else _forward_gdn_layer
            nxt_acts: dict[str, torch.Tensor] = {}
            for c in ctx_names:
                yc, _ = fn(cur_acts[c], ld, ld["weights"], mode="full")
                nxt_acts[c] = yc
            cur_acts = nxt_acts
            if lyr not in retain_layers:
                del ld

    out63_by_ctx = cur_acts  # pre-final_norm backbone hidden states h_63!
    final_norm_w = torch.from_numpy(arm_c.read_fp32("model.language_model.norm.weight", apply_norm_shift=True))
    prop_wall_s = time.perf_counter() - t_prop0

    # Cross-check propagated `_rms_norm_pt(out63, final_norm_w)` against Metal-dumped `prefix_hidden_fp32.npy` & `corpus_hidden_fp32.npy`:
    pref_h_dump = torch.from_numpy(np.load(dump_head / "prefix_hidden_fp32.npy").astype(np.float32))
    corp_h_dump = torch.from_numpy(np.load(dump_head / "corpus_hidden_fp32.npy").astype(np.float32))
    with torch.no_grad():
        prop_pref_normed = torch.cat(
            [_rms_norm_pt(out63_by_ctx[f"prefix{i}"], final_norm_w).reshape(-1, 5120) for i in range(6)], dim=0
        )
        prop_corp_normed = _rms_norm_pt(out63_by_ctx["corpus"], final_norm_w).reshape(-1, 5120)
        l63_pref_rel_l2 = float((prop_pref_normed - pref_h_dump).norm().item() / max(pref_h_dump.norm().item(), 1e-12))
        l63_corp_rel_l2 = float((prop_corp_normed - corp_h_dump).norm().item() / max(corp_h_dump.norm().item(), 1e-12))

    # ==========================================================================
    # PART 1A: Native Shard-18 `mtp.fc` Pre-Fusion Qualification (`§3.4` & `§8`)
    # ==========================================================================
    # Decode `embed_tokens.weight` rows ONLY for the unique token IDs used in corpus & prefixes (`< 300` tokens!):
    embed_full = arm_c.read_fp32("model.language_model.embed_tokens.weight")  # [248320, 5120]
    emb_corpus = torch.from_numpy(embed_full[np.array(corpus_tok_ids, dtype=np.int64)].copy())  # [356, 5120]
    emb_prefixes = [
        torch.from_numpy(embed_full[np.array(p_ids, dtype=np.int64)].copy()) for p_ids in prefix_tok_lists
    ]
    del embed_full

    # Self-certify Qwen3NextRMSNorm `1 + w` offset and `mtp.fc` column order `[norm_emb(e_{t+1}), norm_hid(h_t)]`
    # vs `[norm_hid(h_t), norm_emb(e_{t+1})]` by scoring next-2-token `tok_{t+2}` top-1 accuracy & NLL on `corpus`!
    g_pre_emb = (1.0 + raw_pre_emb) if abs(float(raw_pre_emb.mean().item())) < 0.35 else raw_pre_emb
    g_pre_hid = (1.0 + raw_pre_hid) if abs(float(raw_pre_hid.mean().item())) < 0.35 else raw_pre_hid
    g_mtp_norm = (1.0 + raw_mtp_norm) if abs(float(raw_mtp_norm.mean().item())) < 0.35 else raw_mtp_norm

    with torch.no_grad():
        # Test both pre-final_norm `out63` and post-final_norm `corp_h_dump`, and both concat orders on `t = 0..353 -> tok_{t+2}`:
        tok_t2_target = torch.tensor(corpus_tok_ids[2:], dtype=torch.long)  # [354]
        e_next_corp = _rms_norm_pt(emb_corpus[1:], g_pre_emb)  # [355, 5120] (`e_{t+1}` for `t = 0..354`)
        mtp_order_probe_rows = []
        best_mtp_variant = ("emb_first", "pre_final_norm_out63")
        best_mtp_nll = 1e18
        for h_src_name, h_raw_seq in (
            ("pre_final_norm_out63", out63_by_ctx["corpus"].reshape(-1, 5120)[:-1]),
            ("post_final_norm_dump", corp_h_dump[:-1]),
        ):
            h_norm_c = _rms_norm_pt(h_raw_seq, g_pre_hid)  # [355, 5120]
            for ord_name, cat_t in (
                ("emb_first_concat_emb_hid", torch.cat([e_next_corp, h_norm_c], dim=-1)),
                ("hid_first_concat_hid_emb", torch.cat([h_norm_c, e_next_corp], dim=-1)),
            ):
                fc_out = (cat_t @ mtp_fc_w.T)[None, :, :]  # [1, 355, 5120]
                mtp_y, _ = _forward_attn_layer(fc_out, vmtp_meta, vmtp_meta["weights"], mode="full")
                mtp_fin = _rms_norm_pt(mtp_y[0, :-1, :], g_mtp_norm)  # [354, 5120] predicting tok_{t+2}!
                lg_354 = _chunked_lm_head_logits_fp32(mtp_fin, lm_head_bf16)
                nll = float(F.cross_entropy(lg_354, tok_t2_target).item())
                acc1 = float((lg_354.argmax(dim=-1) == tok_t2_target).to(torch.float32).mean().item())
                mtp_order_probe_rows.append(
                    {
                        "hidden_source": h_src_name,
                        "concat_order": ord_name,
                        "corpus_tok_t_plus_2_nll_nats": round(nll, 6),
                        "corpus_tok_t_plus_2_top1_acc": round(acc1, 6),
                    }
                )
                if nll < best_mtp_nll:
                    best_mtp_nll = nll
                    best_mtp_variant = (ord_name, h_src_name)

        # Also score Phase L's raw `h_63` bypass (no `mtp.fc`, feeding `corp_h_dump[:-2]` directly into `mtp.layers.0`):
        y_byp, _ = _forward_attn_layer(corp_h_dump[:-1][None, :, :], vmtp_meta, vmtp_meta["weights"], mode="full")
        lg_byp = _chunked_lm_head_logits_fp32(_rms_norm_pt(y_byp[0, :-1, :], g_mtp_norm), lm_head_bf16)
        bypass_nll = float(F.cross_entropy(lg_byp, tok_t2_target).item())
        bypass_acc1 = float((lg_byp.argmax(dim=-1) == tok_t2_target).to(torch.float32).mean().item())

        # Build strictly sequence-boundary-safe native pre-fused MTP input sequences (`[1, L_i - 1, 5120]`):
        use_emb_first = best_mtp_variant[0].startswith("emb_first")
        use_pre_fn = best_mtp_variant[1] == "pre_final_norm_out63"

        def _make_mtp_prefused_seq(h_seq_1sd: torch.Tensor, h_dump_sd: torch.Tensor, emb_sd: torch.Tensor) -> torch.Tensor:
            h_base = h_seq_1sd[0, :-1, :] if use_pre_fn else h_dump_sd[:-1, :]
            hn = _rms_norm_pt(h_base, g_pre_hid)
            en = _rms_norm_pt(emb_sd[1:, :], g_pre_emb)
            cat = torch.cat([en, hn], dim=-1) if use_emb_first else torch.cat([hn, en], dim=-1)
            return (cat @ mtp_fc_w.T)[None, :, :]

        pref_offsets = [0, 14, 23, 52, 65, 82, 98]
        mtp_prefused_prefixes = [
            _make_mtp_prefused_seq(
                out63_by_ctx[f"prefix{i}"],
                pref_h_dump[pref_offsets[i] : pref_offsets[i + 1]],
                emb_prefixes[i],
            )
            for i in range(6)
        ]  # lengths `[13, 8, 28, 12, 16, 15]` -> `49` cal + `43` val = `92` intra-prefix pairs (`0` boundary crossings!)
        mtp_prefused_corpus = _make_mtp_prefused_seq(out63_by_ctx["corpus"], corp_h_dump, emb_corpus)  # `[1, 355, 5120]`

    # ==========================================================================
    # PART 1B: Forced-VJP Counterfactual Atlas (`14` Boundaries) & `7` Router Gates
    # ==========================================================================
    def _eval_forced_counterfactual_boundary(
        b_name: str,
        arch_family: str,
        provenance_tag: str,
        meta: dict[str, Any],
        active_keys: list[str],
        fwd_mode: str,
        cal_xs: list[torch.Tensor],
        val_xs: list[torch.Tensor],
        corp_xs: list[torch.Tensor],
    ) -> dict[str, Any]:
        kind = meta["kind"]
        if kind == "gdn":
            fwd_fn = _forward_gdn_layer
            is_gdn = True
        elif kind == "swiglu_standalone":
            fwd_fn = lambda x, m, p, mode="full": _forward_standalone_swiglu(x, m, p)  # noqa: E731
            is_gdn = False
        else:
            fwd_fn = _forward_attn_layer
            is_gdn = False

        base_w = meta["weights"]
        slices = _build_semantic_slices_generic(base_w, active_keys, is_gdn=is_gdn)
        n_grp = len(slices)
        grp_counts = np.array([int(idx.numel()) * int(base_w[k].shape[1]) for (k, _, idx) in slices], dtype=np.int64)
        tot_w = int(np.sum(grp_counts))
        header_bits = float((16 + n_grp) * 8)
        n_cal_tok = sum(int(x.shape[1]) for x in cal_xs)

        # Tier-0: Zero-forward weight block-amax^2 KL (timed!):
        t0 = time.perf_counter()
        s2_t0 = np.array(
            [float(base_w[k][idx].reshape(-1, 128).abs().amax(dim=1).pow(2).mean().item()) for (k, _, idx) in slices],
            dtype=np.float64,
        )
        diag_t0 = compute_sensitivity_kl_diagnostics(s2_t0, grp_counts, metadata_bits_total=header_bits)
        tier0_ms = (time.perf_counter() - t0) * 1000.0

        # Tier-1: 1-forward activation-column energy KL (explicitly timed separately from reference evaluation!):
        t1 = time.perf_counter()
        with torch.no_grad():
            in_col_sq: dict[str, torch.Tensor] = {}
            for xc in cal_xs:
                _, aux = fwd_fn(xc, meta, base_w, mode="full" if kind != "swiglu_standalone" else "swiglu_only")
                if kind == "gdn":
                    act_map = {
                        "linear_attn.in_proj_qkv": aux["u_in"],
                        "linear_attn.in_proj_z": aux["u_in"],
                        "linear_attn.in_proj_a": aux["u_in"],
                        "linear_attn.in_proj_b": aux["u_in"],
                        "linear_attn.out_proj": aux["pre_out"],
                        "mlp.gate_proj": aux["u_mlp"],
                        "mlp.up_proj": aux["u_mlp"],
                        "mlp.down_proj": aux["pre_down"],
                    }
                elif kind == "swiglu_standalone":
                    act_map = {
                        "mlp.gate_proj": aux["u_mlp"],
                        "mlp.up_proj": aux["u_mlp"],
                        "mlp.down_proj": aux["pre_down"],
                    }
                else:
                    act_map = {
                        "self_attn.q_proj": aux["u_in"],
                        "self_attn.k_proj": aux["u_in"],
                        "self_attn.v_proj": aux["u_in"],
                        "self_attn.o_proj": aux["pre_o"],
                        "mlp.gate_proj": aux["u_mlp"],
                        "mlp.up_proj": aux["u_mlp"],
                        "mlp.down_proj": aux["pre_down"],
                    }
                for kp in active_keys:
                    at = act_map[kp]
                    sq = (at.reshape(-1, at.shape[-1]) ** 2).sum(dim=0)
                    in_col_sq[kp] = in_col_sq.get(kp, torch.zeros_like(sq)) + sq
            s2_t1 = np.zeros(n_grp, dtype=np.float64)
            for g_i, (k, _, r_idx) in enumerate(slices):
                w_sl = base_w[k][r_idx]
                amax2 = w_sl.reshape(-1, 128).abs().amax(dim=1).pow(2)
                col_e = in_col_sq[k] / float(n_cal_tok)
                col_blk = col_e.repeat(int(r_idx.numel())).reshape(-1, 128)
                s2_t1[g_i] = float(((col_blk.sum(dim=1)) * amax2).sum().item()) / float(grp_counts[g_i])
            diag_t1 = compute_sensitivity_kl_diagnostics(s2_t1, grp_counts, metadata_bits_total=header_bits)
        tier1_fwd_ms = (time.perf_counter() - t1) * 1000.0

        # FORCED Tier-2: 4 Rademacher VJP probes on EVERY boundary (measuring per-probe sample variance for LCB gate!):
        t2 = time.perf_counter()
        gen_h = torch.Generator().manual_seed(20261299 + len(b_name))
        pm_req = {k: (base_w[k].clone().requires_grad_(True) if k in active_keys else base_w[k]) for k in base_w}
        per_probe_s2 = np.zeros((4, n_grp), dtype=np.float64)
        for p_idx in range(4):
            for k in active_keys:
                if pm_req[k].grad is not None:
                    pm_req[k].grad.zero_()
            loss_h = torch.tensor(0.0, dtype=torch.float32)
            for xc in cal_xs:
                yc, _ = fwd_fn(xc, meta, pm_req, mode=fwd_mode)
                rad = torch.randint(0, 2, yc.shape, generator=gen_h, dtype=torch.float32) * 2.0 - 1.0
                loss_h = loss_h + (yc * rad).sum()
            loss_h.backward()
            for g_i, (k, _, r_idx) in enumerate(slices):
                gr = pm_req[k].grad
                assert gr is not None
                g_sl = gr[r_idx].reshape(-1, 128)
                w_sl = base_w[k][r_idx].reshape(-1, 128)
                amax2 = (w_sl.abs().amax(dim=1) ** 2).to(torch.float64)
                per_probe_s2[p_idx, g_i] = float(
                    (g_sl.to(torch.float64).pow(2).sum(dim=1) * amax2).sum().item()
                ) / (float(n_cal_tok) * float(grp_counts[g_i]))

        vjp_s2 = np.mean(per_probe_s2, axis=0)
        # Jackknife / leave-one-probe-out LCB95 on VJP KL:
        jk_kls = [
            compute_sensitivity_kl_diagnostics(
                np.mean(np.delete(per_probe_s2, j_i, axis=0), axis=0), grp_counts, metadata_bits_total=header_bits
            )["kl_w_to_q_nats"]
            for j_i in range(4)
        ]
        jk_se = math.sqrt(3.0 * float(np.var(jk_kls)))
        diag_t2 = compute_sensitivity_kl_diagnostics(vjp_s2, grp_counts, metadata_bits_total=header_bits)
        vjp_kl_lcb95 = max(0.0, float(diag_t2["kl_w_to_q_nats"]) - 1.96 * jk_se)

        dp_prov = solve_discrete_bit_allocation_with_provenance(
            vjp_s2,
            grp_counts,
            mean_bits_target=4.0,
            metadata_bits_total=header_bits,
            b_min=2,
            b_max=8,
            dp_max_cells=600_000,
            force_also_greedy=True,
        )
        tier2_bwd_ms = (time.perf_counter() - t2) * 1000.0

        # Evaluate BOTH Uniform-4b AND Forced-VJP-Allocated bits on `val` (prefix3..5) and `corpus` (356 tok)!
        with torch.no_grad():
            ref_val = torch.cat([fwd_fn(x, meta, base_w, mode=fwd_mode)[0].reshape(-1, 5120) for x in val_xs], dim=0)
            ref_corp = fwd_fn(corp_xs[0], meta, base_w, mode=fwd_mode)[0].reshape(-1, 5120)

            def _eval_bvec(b_vec: list[int], charge_hdr: bool) -> tuple[int, float, float]:
                pm_q = {k: w.clone() for k, w in base_w.items()}
                nb = (16 + n_grp) if charge_hdr else 16
                for g_i, (k, _, r_idx) in enumerate(slices):
                    dq, sb = _block128_quantize_dequantize_fp32_clean(base_w[k][r_idx], int(b_vec[g_i]))
                    pm_q[k][r_idx] = dq
                    nb += sb
                qv = torch.cat([fwd_fn(x, meta, pm_q, mode=fwd_mode)[0].reshape(-1, 5120) for x in val_xs], dim=0)
                qc = fwd_fn(corp_xs[0], meta, pm_q, mode=fwd_mode)[0].reshape(-1, 5120)
                ev_e = float((qv - ref_val).norm().item() / max(ref_val.norm().item(), 1e-12))
                co_e = float((qc - ref_corp).norm().item() / max(ref_corp.norm().item(), 1e-12))
                return nb, ev_e, co_e

            bytes_u, val_u, corp_u = _eval_bvec([4] * n_grp, charge_hdr=False)
            b_forced = dp_prov["bits"]
            has_non4 = any(b != 4 for b in b_forced)
            if has_non4:
                bytes_f, val_f, corp_f = _eval_bvec(b_forced, charge_hdr=True)
            else:
                bytes_f, val_f, corp_f = bytes_u, val_u, corp_u

        has_attn_roles = ("self_attn.v_proj" in active_keys) and ("self_attn.q_proj" in active_keys)
        phasel_t2_trig = bool(has_attn_roles or diag_t0["kl_w_to_q_nats"] >= 0.02)

        return {
            "boundary": b_name,
            "arch_family": arch_family,
            "provenance": provenance_tag,
            "groups_512": n_grp,
            "weights_count": tot_w,
            "tier0_weight_kl_nats": round(float(diag_t0["kl_w_to_q_nats"]), 6),
            "tier1_act_kl_nats": round(float(diag_t1["kl_w_to_q_nats"]), 6),
            "forced_tier2_vjp_kl_nats": round(float(diag_t2["kl_w_to_q_nats"]), 6),
            "forced_tier2_vjp_kl_lcb95_nats": round(vjp_kl_lcb95, 6),
            "tier0_wall_ms": round(tier0_ms, 2),
            "tier1_1fwd_wall_ms": round(tier1_fwd_ms, 2),
            "tier2_4vjp_wall_ms": round(tier2_bwd_ms, 2),
            "dp_solver_used": dp_prov["solver_used"],
            "dp_exact_optimal_guaranteed": dp_prov["exact_optimal_guaranteed"],
            "dp_predicted_l2_gain": dp_prov["l2_gain_vs_uniform"],
            "greedy_vs_exact_dp_distortion_ratio": dp_prov["greedy_vs_exact_dp_distortion_ratio"],
            "phasel_would_trigger_tier2": phasel_t2_trig,
            "uniform_bytes": bytes_u,
            "forced_routed_bytes": bytes_f,
            "budget_respected": bool(bytes_f <= bytes_u),
            "val_46tok_uniform_rel_l2": round(val_u, 6),
            "val_46tok_forced_routed_rel_l2": round(val_f, 6),
            "val_46tok_forced_gain_x": round(val_u / max(val_f, 1e-12), 4),
            "corpus_356tok_uniform_rel_l2": round(corp_u, 6),
            "corpus_356tok_forced_routed_rel_l2": round(corp_f, 6),
            "corpus_356tok_forced_gain_x": round(corp_u / max(corp_f, 1e-12), 4),
        }

    def _split_io(in_map: dict[str, torch.Tensor]) -> tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]:
        return ([in_map[c] for c in cal_ctxs], [in_map[c] for c in eval46_ctxs], [in_map["corpus"]])

    # Evaluate all 14 boundaries (including previously abstaining GDN & SwiGLU + late L50..L63 + native-prefused vs raw-h63 MTP0!):
    forced_boundaries = [
        _eval_forced_counterfactual_boundary(
            "B01_Vendor_L21_SwiGLU_3Proj",
            "SwiGLU",
            "VENDOR_BF16",
            v21_mlp_meta,
            list(v21_mlp_meta["weights"].keys()),
            "swiglu_only",
            *_split_io({c: captures[c]["in22"] for c in ctx_names}),
        ),
        _eval_forced_counterfactual_boundary(
            "B02_Vendor_L22_GDN_5Proj",
            "GDN",
            "VENDOR_BF16",
            v22_meta,
            [k for k in v22_meta["weights"] if k.startswith("linear_attn.")],
            "gdn_only",
            *_split_io({c: captures[c]["in22"] for c in ctx_names}),
        ),
        _eval_forced_counterfactual_boundary(
            "B03_Vendor_L22_SwiGLU_3Proj",
            "SwiGLU",
            "VENDOR_BF16",
            v22_meta,
            [k for k in v22_meta["weights"] if k.startswith("mlp.")],
            "swiglu_only",
            *_split_io({c: captures[c]["in22"] for c in ctx_names}),
        ),
        _eval_forced_counterfactual_boundary(
            "B04_Vendor_L23_Attn_4Proj",
            "FullAttn",
            "VENDOR_BF16",
            v23_meta,
            [k for k in v23_meta["weights"] if k.startswith("self_attn.")],
            "attn_only",
            *_split_io({c: captures[c]["cap_out22"] for c in ctx_names}),
        ),
        _eval_forced_counterfactual_boundary(
            "B05_ArmC_L24_GDN_5Proj",
            "GDN",
            "ARM_C_CAUSAL",
            retained_armc[24],
            [k for k in retained_armc[24]["weights"] if k.startswith("linear_attn.")],
            "gdn_only",
            *_split_io(saved_inputs[24]),
        ),
        _eval_forced_counterfactual_boundary(
            "B06_ArmC_L25_SwiGLU_3Proj",
            "SwiGLU",
            "ARM_C_CAUSAL",
            retained_armc[25],
            [k for k in retained_armc[25]["weights"] if k.startswith("mlp.")],
            "swiglu_only",
            *_split_io(saved_inputs[25]),
        ),
        _eval_forced_counterfactual_boundary(
            "B07_ArmC_L27_Attn_4Proj",
            "FullAttn",
            "ARM_C_CAUSAL",
            retained_armc[27],
            [k for k in retained_armc[27]["weights"] if k.startswith("self_attn.")],
            "attn_only",
            *_split_io(saved_inputs[27]),
        ),
        _eval_forced_counterfactual_boundary(
            "B08_ArmC_L31_Attn_4Proj",
            "FullAttn",
            "ARM_C_CAUSAL",
            retained_armc[31],
            [k for k in retained_armc[31]["weights"] if k.startswith("self_attn.")],
            "attn_only",
            *_split_io(saved_inputs[31]),
        ),
        _eval_forced_counterfactual_boundary(
            "B09_ArmC_L50_LateGDN_5Proj",
            "GDN",
            "ARM_C_CAUSAL",
            retained_armc[50],
            [k for k in retained_armc[50]["weights"] if k.startswith("linear_attn.")],
            "gdn_only",
            *_split_io(saved_inputs[50]),
        ),
        _eval_forced_counterfactual_boundary(
            "B10_ArmC_L51_LateAttn_4Proj",
            "FullAttn",
            "ARM_C_CAUSAL",
            retained_armc[51],
            [k for k in retained_armc[51]["weights"] if k.startswith("self_attn.")],
            "attn_only",
            *_split_io(saved_inputs[51]),
        ),
        _eval_forced_counterfactual_boundary(
            "B11_ArmC_L58_LateSwiGLU_3Proj",
            "SwiGLU",
            "ARM_C_CAUSAL",
            retained_armc[58],
            [k for k in retained_armc[58]["weights"] if k.startswith("mlp.")],
            "swiglu_only",
            *_split_io(saved_inputs[58]),
        ),
        _eval_forced_counterfactual_boundary(
            "B12_ArmC_L59_LateAttn_4Proj",
            "FullAttn",
            "ARM_C_CAUSAL",
            retained_armc[59],
            [k for k in retained_armc[59]["weights"] if k.startswith("self_attn.")],
            "attn_only",
            *_split_io(saved_inputs[59]),
        ),
        _eval_forced_counterfactual_boundary(
            "B13_ArmC_L63_FinalAttn_4Proj",
            "FullAttn",
            "ARM_C_CAUSAL",
            retained_armc[63],
            [k for k in retained_armc[63]["weights"] if k.startswith("self_attn.")],
            "attn_only",
            *_split_io(saved_inputs[63]),
        ),
        _eval_forced_counterfactual_boundary(
            "B14_Vendor_MTP0_NativePreFused_Attn_4Proj",
            "FullAttn",
            "VENDOR_BF16_NATIVE_MTP_FC",
            vmtp_meta,
            [k for k in vmtp_meta["weights"] if k.startswith("self_attn.")],
            "attn_only",
            mtp_prefused_prefixes[:3],
            mtp_prefused_prefixes[3:],
            [mtp_prefused_corpus],
        ),
    ]

    # Side-by-side raw-h63 bypass control for MTP0 (`§3.4`):
    mtp_bypass_ctrl = _eval_forced_counterfactual_boundary(
        "Control_Vendor_MTP0_RawH63Bypass_Attn_4Proj",
        "FullAttn",
        "VENDOR_BF16_RAW_H63_BYPASS_CONTROL",
        vmtp_meta,
        [k for k in vmtp_meta["weights"] if k.startswith("self_attn.")],
        "attn_only",
        [pref_h_dump[:52][None, :, :]],
        [pref_h_dump[52:][None, :, :]],
        [corp_h_dump[None, :, :]],
    )

    # Fit router thresholds ONLY on `val_46tok` (`prefix3..5`), evaluate on disjoint `corpus_356tok`!
    # True counterfactual benefit on corpus: `forced_gain >= 1.03` (`> 3%` genuine error reduction).
    def _score_router_gate(
        gate_name: str,
        probe_fn: Any,
        apply_fn: Any,
        charges_tier1_fwd: bool,
    ) -> dict[str, Any]:
        tot_diag_ms = 0.0
        corp_gains = []
        oracle_gains = []
        fp_count = 0
        fn_count = 0
        probed_cnt = 0
        routed_cnt = 0
        for row in forced_boundaries:
            tot_diag_ms += row["tier0_wall_ms"]
            if charges_tier1_fwd:
                tot_diag_ms += row["tier1_1fwd_wall_ms"]
            do_vjp = bool(probe_fn(row))
            if do_vjp:
                probed_cnt += 1
                tot_diag_ms += row["tier2_4vjp_wall_ms"]
            do_route = bool(do_vjp and apply_fn(row))
            if do_route:
                routed_cnt += 1
            act_g = row["corpus_356tok_forced_gain_x"] if do_route else 1.0
            orc_g = max(1.0, row["corpus_356tok_forced_gain_x"])
            corp_gains.append(act_g)
            oracle_gains.append(orc_g)
            worth_it = row["corpus_356tok_forced_gain_x"] >= 1.03
            if do_route and row["corpus_356tok_forced_gain_x"] < 0.995:
                fp_count += 1
            if worth_it and not do_route:
                fn_count += 1

        gm_gain = float(np.exp(np.mean(np.log(np.maximum(corp_gains, 1e-12)))))
        gm_orc = float(np.exp(np.mean(np.log(np.maximum(oracle_gains, 1e-12)))))
        return {
            "router_gate": gate_name,
            "vjp_boundaries_probed": f"{probed_cnt}/{len(forced_boundaries)}",
            "boundaries_routed_nonuniform": f"{routed_cnt}/{len(forced_boundaries)}",
            "total_diagnostic_wall_ms_charged": round(tot_diag_ms, 2),
            "heldout_corpus_geomean_gain_x": round(gm_gain, 4),
            "regret_vs_counterfactual_oracle_pct": round(100.0 * (gm_orc - gm_gain) / gm_orc, 3),
            "false_positive_degradations": fp_count,
            "false_negative_missed_wins": fn_count,
        }

    # Calibrate Tier-0 and Tier-1 thresholds on `val_46tok` ONLY (`val_46tok_forced_gain_x >= 1.03`):
    pos_val = [r for r in forced_boundaries if r["val_46tok_forced_gain_x"] >= 1.03]
    t0_cal_thr = min((r["tier0_weight_kl_nats"] for r in pos_val), default=0.02) * 0.95
    t1_cal_thr = min((r["tier1_act_kl_nats"] for r in pos_val), default=0.02) * 0.95

    router_benchmark = [
        _score_router_gate("G0_Always_Uniform_4b", lambda r: False, lambda r: False, charges_tier1_fwd=False),
        _score_router_gate(
            "G1_Tier0_WeightKL_Only_ZeroFwd",
            lambda r: r["tier0_weight_kl_nats"] >= t0_cal_thr,
            lambda r: r["dp_predicted_l2_gain"] >= 1.04,
            charges_tier1_fwd=False,
        ),
        _score_router_gate(
            "G2_Tier1_1Fwd_ActKL_Only",
            lambda r: r["tier1_act_kl_nats"] >= t1_cal_thr,
            lambda r: r["dp_predicted_l2_gain"] >= 1.04,
            charges_tier1_fwd=True,
        ),
        _score_router_gate(
            "G3_Arch_Family_FullAttn_Prior_ZeroFwd",
            lambda r: r["arch_family"] == "FullAttn",
            lambda r: r["dp_predicted_l2_gain"] >= 1.04,
            charges_tier1_fwd=False,
        ),
        _score_router_gate(
            "G4_PhaseL_Cascade_Charged_With_Tier1Fwd",
            lambda r: r["phasel_would_trigger_tier2"],
            lambda r: r["dp_predicted_l2_gain"] >= 1.05,
            charges_tier1_fwd=True,
        ),
        _score_router_gate(
            "G5_Joint_Tier0_Plus_Role_ZeroUnneededFwd",
            lambda r: (r["arch_family"] == "FullAttn") or (r["tier0_weight_kl_nats"] >= 0.025),
            lambda r: r["dp_predicted_l2_gain"] >= 1.04,
            charges_tier1_fwd=False,
        ),
        _score_router_gate(
            "G6_Uncertainty_LCB95_Progressive",
            lambda r: (r["arch_family"] == "FullAttn") or (r["tier0_weight_kl_nats"] >= 0.02),
            lambda r: (r["forced_tier2_vjp_kl_lcb95_nats"] >= 0.05) and (r["dp_predicted_l2_gain"] >= 1.04),
            charges_tier1_fwd=False,
        ),
        _score_router_gate(
            "G7_Always_Force_4VJP_Counterfactual_Ceiling",
            lambda r: True,
            lambda r: r["dp_predicted_l2_gain"] >= 1.04,
            charges_tier1_fwd=False,
        ),
    ]

    # ==========================================================================
    # PART 2: `QWEN38-LATE-ATTN-WRPR-READONLY-1` (`§9` — Banked Study Authorized)
    # ==========================================================================
    def _calibrate_and_eval_vproj_wrpr(
        label: str,
        provenance_tag: str,
        meta: dict[str, Any],
        cal_xs: list[torch.Tensor],
        ev_corp_x: torch.Tensor,
        rank_r: int = 32,
        factor_bits: int = 8,
        damping_rel: float = 0.05,
        use_wrpr_v2_mixed: bool = False,
    ) -> dict[str, Any]:
        wv_np = meta["weights"]["self_attn.v_proj"].numpy().astype(np.float64)  # [1024, 5120]
        with torch.no_grad():
            u_cal = (
                torch.cat([_rms_norm_pt(x, meta["ln_in"]).reshape(-1, 5120) for x in cal_xs], dim=0)
                .numpy()
                .astype(np.float64)
            )
            ref_a, _ = _forward_attn_layer(ev_corp_x, meta, meta["weights"], mode="attn_only")

        gen_v = torch.Generator().manual_seed(20261251 + len(label))
        wv_req = meta["weights"]["self_attn.v_proj"].clone().requires_grad_(True)
        pm_v = dict(meta["weights"])
        pm_v["self_attn.v_proj"] = wv_req
        row_g = np.zeros(1024, dtype=np.float64)
        n_cal_t = sum(int(x.shape[1]) for x in cal_xs)
        for _ in range(4):
            if wv_req.grad is not None:
                wv_req.grad.zero_()
            lv = torch.tensor(0.0, dtype=torch.float32)
            for xc in cal_xs:
                yv, _ = _forward_attn_layer(xc, meta, pm_v, mode="attn_only")
                rad = torch.randint(0, 2, yv.shape, generator=gen_v, dtype=torch.float32) * 2.0 - 1.0
                lv = lv + (yv * rad).sum()
            lv.backward()
            assert wv_req.grad is not None
            row_g += wv_req.grad.to(torch.float64).pow(2).mean(dim=1).numpy() / (4.0 * float(n_cal_t))

        rg_sq = np.sqrt(row_g + damping_rel * max(float(np.mean(row_g)), 1e-30))
        gv_sq = np.diag(rg_sq)
        gv_inv = np.diag(1.0 / rg_sq)

        cx = (u_cal.T @ u_cal) / float(u_cal.shape[0])
        lam = damping_rel * max(float(np.trace(cx) / 5120.0), 1e-30)
        ev_c, evec_c = np.linalg.eigh(cx)
        ed = np.sqrt(np.maximum(ev_c, 0.0) + lam)
        cx_sq = (evec_c * ed[None, :]) @ evec_c.T
        cx_inv = (evec_c * (1.0 / ed)[None, :]) @ evec_c.T

        bl_4b = pack_wrpr_container(wv_np, base_bits=4, repair_kind="none", block_size=128)
        bl_5b = pack_wrpr_container(wv_np, base_bits=5, repair_kind="none", block_size=128)

        if not use_wrpr_v2_mixed:
            bl_rep = pack_wrpr_container(
                wv_np,
                base_bits=4,
                repair_kind="task_lowrank",
                rank_r=rank_r,
                g_sqrt=gv_sq,
                g_pinv_sqrt=gv_inv,
                cx_sqrt=cx_sq,
                cx_pinv_sqrt=cx_inv,
                block_size=128,
            )
            wv_rep, wv_base_dec, _ = cold_unpack_wrpr_container(bl_rep)
            u_fac = np.zeros((1024, 0), dtype=np.float64)
            v_fac = np.zeros((0, 5120), dtype=np.float64)
        else:
            # 4 KV-head row slices `[256, 5120]` each; allocate mixed base bits OR uniform 4b + `factor_bits` low-rank in `WRPR\x02`!
            kv_slices = [(0, 256), (256, 512), (512, 768), (768, 1024)]
            bl_rep = pack_wrpr_v2_container(
                wv_np,
                kv_slices,
                [4, 4, 4, 4],
                rank_r=rank_r,
                factor_bits=factor_bits,
                g_sqrt=gv_sq,
                g_pinv_sqrt=gv_inv,
                cx_sqrt=cx_sq,
                cx_pinv_sqrt=cx_inv,
                block_size=128,
            )
            dec2 = cold_unpack_wrpr_v2_container(bl_rep)
            wv_rep = dec2["w_repaired"]
            wv_base_dec = dec2["w_base"]
            u_fac = dec2["u_factor"]
            v_fac = dec2["v_factor"]

        # Unweighted Frobenius low-rank negative control:
        bl_frob = pack_wrpr_container(wv_np, base_bits=4, repair_kind="frob_lowrank", rank_r=rank_r, block_size=128)
        wv_frob, _, _ = cold_unpack_wrpr_container(bl_frob)
        wv_4b, _, _ = cold_unpack_wrpr_container(bl_4b)
        wv_5b, _, _ = cold_unpack_wrpr_container(bl_5b)

        with torch.no_grad():

            def _attn_err(w_cand: np.ndarray) -> float:
                pm_c = dict(meta["weights"])
                pm_c["self_attn.v_proj"] = torch.from_numpy(w_cand.astype(np.float32))
                yc, _ = _forward_attn_layer(ev_corp_x, meta, pm_c, mode="attn_only")
                return float((yc - ref_a).norm().item() / max(ref_a.norm().item(), 1e-12))

            e4 = _attn_err(wv_4b)
            efrob = _attn_err(wv_frob)
            erep = _attn_err(wv_rep)
            e5 = _attn_err(wv_5b)

        return {
            "layer": label,
            "provenance": provenance_tag,
            "rank_r": rank_r,
            "factor_bits": factor_bits,
            "damping_rel": damping_rel,
            "cal_tokens": n_cal_t,
            "bytes_4b": len(bl_4b),
            "bytes_wrpr": len(bl_rep),
            "bytes_5b": len(bl_5b),
            "wrpr_saves_bytes_vs_5b": len(bl_5b) - len(bl_rep),
            "corpus356_rel_l2_4b": round(e4, 6),
            "corpus356_rel_l2_frob_svd_ctrl": round(efrob, 6),
            "corpus356_rel_l2_task_wrpr": round(erep, 6),
            "corpus356_rel_l2_5b": round(e5, 6),
            "task_wrpr_gain_vs_4b_x": round(e4 / max(erep, 1e-12), 4),
            "task_wrpr_beats_5b": bool(erep < e5),
            "_wv_4b": wv_4b,
            "_wv_rep": wv_rep,
            "_wv_5b": wv_5b,
            "_wv_base_dec": wv_base_dec,
            "_u_fac": u_fac,
            "_v_fac": v_fac,
        }

    # Evaluate `L23 (Vendor)` + all 4 Late Full-Attention layers `L51, L55, L59, L63 (Arm C)` + `MTP0 (Vendor Native-PreFused)`:
    late_band_targets = [
        (
            "L23_Vendor_MidTower_Reverify",
            "VENDOR_BF16",
            v23_meta,
            [captures[c]["cap_out22"] for c in cal_ctxs],
            captures["corpus"]["cap_out22"],
        ),
        (
            "L51_ArmC_LateBand",
            "ARM_C_QUANTIZED_WEIGHTS_AND_CAUSAL_ACTIVATIONS",
            retained_armc[51],
            [saved_inputs[51][c] for c in cal_ctxs],
            saved_inputs[51]["corpus"],
        ),
        (
            "L55_ArmC_LateBand",
            "ARM_C_QUANTIZED_WEIGHTS_AND_CAUSAL_ACTIVATIONS",
            retained_armc[55],
            [saved_inputs[55][c] for c in cal_ctxs],
            saved_inputs[55]["corpus"],
        ),
        (
            "L59_ArmC_LatePeak",
            "ARM_C_QUANTIZED_WEIGHTS_AND_CAUSAL_ACTIVATIONS",
            retained_armc[59],
            [saved_inputs[59][c] for c in cal_ctxs],
            saved_inputs[59]["corpus"],
        ),
        (
            "L63_ArmC_FinalAttn",
            "ARM_C_QUANTIZED_WEIGHTS_AND_CAUSAL_ACTIVATIONS",
            retained_armc[63],
            [saved_inputs[63][c] for c in cal_ctxs],
            saved_inputs[63]["corpus"],
        ),
        (
            "MTP0_Vendor_NativePreFused",
            "VENDOR_BF16_NATIVE_MTP_FC_PREFUSED",
            vmtp_meta,
            mtp_prefused_prefixes[:3],
            mtp_prefused_corpus,
        ),
    ]
    late_wrpr_raw = [
        _calibrate_and_eval_vproj_wrpr(lb, pv, md, cx_l, ev_x, rank_r=32, factor_bits=8, use_wrpr_v2_mixed=True)
        for (lb, pv, md, cx_l, ev_x) in late_band_targets
    ]
    # Also exact `WRPR\x01` byte-identity check on L23 (`2,703,381` / `2,900,119` / `3,358,741`):
    l23_v1_recheck = _calibrate_and_eval_vproj_wrpr(
        "L23_Vendor_WRPRv1_ExactRecheck",
        "VENDOR_BF16",
        v23_meta,
        [captures[c]["cap_out22"] for c in cal_ctxs],
        captures["corpus"]["cap_out22"],
        rank_r=32,
        use_wrpr_v2_mixed=False,
    )

    # Ablations on Late Peak `L59` (Rank `8..64`, Factor precision `4, 8, 16`, Cal tokens `14, 52, 98`, Damping `1e-3, 5e-2, 0.25`):
    l59_ablations = []
    for r_sw, fb_sw, cal_tag, cal_list, dmp in (
        (8, 8, "52tok", cal_ctxs, 0.05),
        (16, 8, "52tok", cal_ctxs, 0.05),
        (32, 4, "52tok", cal_ctxs, 0.05),
        (32, 8, "52tok", cal_ctxs, 0.05),
        (32, 16, "52tok", cal_ctxs, 0.05),
        (64, 4, "52tok", cal_ctxs, 0.05),
        (32, 8, "14tok", ["prefix0"], 0.05),
        (32, 8, "98tok", [f"prefix{i}" for i in range(6)], 0.05),
        (32, 8, "52tok", cal_ctxs, 0.001),
        (32, 8, "52tok", cal_ctxs, 0.25),
    ):
        ab = _calibrate_and_eval_vproj_wrpr(
            f"L59_r{r_sw}_fb{fb_sw}_{cal_tag}_d{dmp}",
            "ARM_C_CAUSAL",
            retained_armc[59],
            [saved_inputs[59][c] for c in cal_list],
            saved_inputs[59]["corpus"],
            rank_r=r_sw,
            factor_bits=fb_sw,
            damping_rel=dmp,
            use_wrpr_v2_mixed=True,
        )
        l59_ablations.append({k: v for k, v in ab.items() if not k.startswith("_")})

    # Factorized `y = x W_base^T + (x V^T) U^T` vs Rematerialized `(W_base + U V) x` execution benchmark on real `L59 v_proj` (`[1024, 5120]`, `356` tokens):
    l59_rec = late_wrpr_raw[3]
    wb32 = torch.from_numpy(l59_rec["_wv_base_dec"].astype(np.float32))
    uf32 = torch.from_numpy(l59_rec["_u_fac"].astype(np.float32))  # [1024, 32]
    vf32 = torch.from_numpy(l59_rec["_v_fac"].astype(np.float32))  # [32, 5120]
    x356 = _rms_norm_pt(saved_inputs[59]["corpus"], retained_armc[59]["ln_in"]).reshape(-1, 5120)
    with torch.no_grad():
        _ = x356 @ wb32.T + (x356 @ vf32.T) @ uf32.T
        t0 = time.perf_counter()
        for _ in range(40):
            y_fac356 = x356 @ wb32.T + (x356 @ vf32.T) @ uf32.T
        fac_vproj_ms = (time.perf_counter() - t0) * 1000.0 / 40.0

        t0 = time.perf_counter()
        for _ in range(40):
            w_remat = wb32 + uf32 @ vf32
            y_mat356 = x356 @ w_remat.T
        remat_vproj_ms = (time.perf_counter() - t0) * 1000.0 / 40.0
        fac_parity_err = float((y_fac356 - y_mat356).abs().max().item())

    # End-to-End Downstream `L59 .. L63 -> final_norm -> Shard-18 lm_head` Next-Token Logit KL (`corpus` 356 tok + `prefix3..5` 46 tok = `402` held-out tokens!):
    l63_rec = late_wrpr_raw[4]
    with torch.no_grad():
        eval_402_in59 = torch.cat(
            [saved_inputs[59][c] for c in eval46_ctxs] + [saved_inputs[59]["corpus"]], dim=1
        )  # wait: run per-sequence so causal attention masks never cross contexts!

        def _run_l59_to_63_normed(wv59_override: np.ndarray | None, wv63_override: np.ndarray | None) -> torch.Tensor:
            outs = []
            for c_nm in eval46_ctxs + ["corpus"]:
                h_c = saved_inputs[59][c_nm]
                for lyr_i in range(59, 64):
                    md_i = retained_armc[lyr_i]
                    pm_i = dict(md_i["weights"])
                    if lyr_i == 59 and wv59_override is not None:
                        pm_i["self_attn.v_proj"] = torch.from_numpy(wv59_override.astype(np.float32))
                    elif lyr_i == 63 and wv63_override is not None:
                        pm_i["self_attn.v_proj"] = torch.from_numpy(wv63_override.astype(np.float32))
                    fn_i = _forward_attn_layer if md_i["kind"] == "attn" else _forward_gdn_layer
                    h_c, _ = fn_i(h_c, md_i, pm_i, mode="full")
                outs.append(_rms_norm_pt(h_c, final_norm_w).reshape(-1, 5120))
            return torch.cat(outs, dim=0)  # [402, 5120]

        del eval_402_in59
        h_ref_402 = _run_l59_to_63_normed(None, None)
        h_4b_402 = _run_l59_to_63_normed(l59_rec["_wv_4b"], l63_rec["_wv_4b"])
        h_wrpr_402 = _run_l59_to_63_normed(l59_rec["_wv_rep"], l63_rec["_wv_rep"])
        h_5b_402 = _run_l59_to_63_normed(l59_rec["_wv_5b"], l63_rec["_wv_5b"])

        lg_ref_402 = _chunked_lm_head_logits_fp32(h_ref_402, lm_head_bf16)
        kl_4b = _logit_kl_and_top1_agreement(lg_ref_402, _chunked_lm_head_logits_fp32(h_4b_402, lm_head_bf16))
        kl_wrpr = _logit_kl_and_top1_agreement(lg_ref_402, _chunked_lm_head_logits_fp32(h_wrpr_402, lm_head_bf16))
        kl_5b = _logit_kl_and_top1_agreement(lg_ref_402, _chunked_lm_head_logits_fp32(h_5b_402, lm_head_bf16))
        del lg_ref_402

    late_wrpr_clean = [{k: v for k, v in r.items() if not k.startswith("_")} for r in late_wrpr_raw]

    # ==========================================================================
    # PART 3: `MULTILAYER-RESIDUAL-INTERFERENCE-0` (`§10` & `§3.5`)
    # ==========================================================================
    # 3A. Two-Sided Golub-Kahan Block Lanczos SVD on Homogeneous All-Arm-C Chains (`L58..L63` & `L22..L23` Arm C vs Vendor)
    #     across Multiple Contexts (`prefix0, prefix2, prefix4`) & Early/Mid/Final Token Positions!
    z0_64 = torch.zeros((8, 5120), dtype=torch.float64)

    def _run_gk_on_layer_token(md: dict[str, Any], x_in_32: torch.Tensor, tok_pos: int, seed: int) -> dict[str, Any]:
        xb = x_in_32.to(torch.float64)
        w64 = {k: v.to(torch.float64) for k, v in md["weights"].items()}
        fn = _forward_attn_layer if md["kind"] == "attn" else _forward_gdn_layer

        def _f_b(delta_b: torch.Tensor) -> torch.Tensor:
            bsz = int(delta_b.shape[0])
            xm = xb.expand(bsz, -1, -1).clone()
            xm[:, tok_pos, :] = xm[:, tok_pos, :] + delta_b
            return fn(xm, md, w64, mode="full")[0][:, tok_pos, :]

        def _bjvp(v_np: np.ndarray) -> np.ndarray:
            bsz = int(v_np.shape[1])
            z_b = z0_64[:bsz]
            _, jv = torch.autograd.functional.jvp(_f_b, (z_b,), (torch.from_numpy(v_np.T.copy()),))
            return jv.detach().numpy().T

        def _bvjp(u_np: np.ndarray) -> np.ndarray:
            bsz = int(u_np.shape[1])
            z_b = z0_64[:bsz]
            _, jtu = torch.autograd.functional.vjp(_f_b, (z_b,), (torch.from_numpy(u_np.T.copy()),))
            return jtu[0].detach().numpy().T

        return two_sided_golub_kahan_block_svd(_bjvp, _bvjp, dim=5120, k_top=6, block_b=8, n_steps=10, seed=seed)

    # Homogeneous All-Arm-C 6-layer late chain `L58 -> L59 -> L60 -> L61 -> L62 -> L63` on `prefix0` (`t = 13`):
    late_chain_svd_rows = []
    u_prev_late: np.ndarray | None = None
    principal_angles_late = []
    for idx_l, lyr_k in enumerate(range(58, 64)):
        md_k = retained_armc[lyr_k]
        gk_res = _run_gk_on_layer_token(md_k, saved_inputs[lyr_k]["prefix0"], tok_pos=13, seed=580 + idx_l)
        if u_prev_late is not None:
            cos_p = np.clip(np.linalg.svd(u_prev_late.T @ gk_res["V"], compute_uv=False), 0.0, 1.0)
            degs = [round(float(math.degrees(math.acos(float(c)))), 3) for c in cos_p]
            principal_angles_late.append({"interface": f"L{lyr_k - 1}->L{lyr_k}", "principal_angles_deg": degs})
        u_prev_late = gk_res["U"]
        late_chain_svd_rows.append(
            {
                "layer": f"L{lyr_k}_ArmC_{'FullAttn' if lyr_k in FULL_ATTN_LAYERS else 'GDN'}",
                "provenance": "HOMOGENEOUS_ALL_ARM_C",
                "krylov_dim": gk_res["krylov_dim"] if "krylov_dim" in gk_res else gk_res["krylov_subspace_dim"],
                "top6_singular_values": [round(x, 6) for x in gk_res["singular_values"]],
                "strictly_descending": gk_res["strictly_descending"],
                "max_rel_forward_residual": gk_res["max_rel_forward_residual"],
                "max_rel_adjoint_residual": gk_res["max_rel_adjoint_residual"],
                "left_orth_err": gk_res["left_orthonormality_frob_err"],
                "right_orth_err": gk_res["right_orthonormality_frob_err"],
            }
        )

    # Multi-Context & Multi-Token-Position Audit (`early t=2`, `mid t=L//2`, `final t=L-1`) + Homogeneous Arm-C vs Vendor L23 check:
    multi_ctx_tok_rows = []
    for ctx_t, t_pos, pos_tag in (
        ("prefix0", 2, "early_t2"),
        ("prefix0", 7, "mid_t7"),
        ("prefix2", 14, "mid_t14"),
        ("prefix2", 28, "final_t28"),
        ("prefix4", 16, "final_t16"),
    ):
        gk_c = _run_gk_on_layer_token(retained_armc[59], saved_inputs[59][ctx_t], tok_pos=t_pos, seed=700 + t_pos)
        multi_ctx_tok_rows.append(
            {
                "layer": "L59_ArmC_FullAttn",
                "context": ctx_t,
                "token_position": pos_tag,
                "sigma1": round(gk_c["singular_values"][0], 6),
                "sigma6": round(gk_c["singular_values"][5], 6),
                "max_rel_forward_residual": gk_c["max_rel_forward_residual"],
                "max_rel_adjoint_residual": gk_c["max_rel_adjoint_residual"],
            }
        )
    gk_l23_armc = _run_gk_on_layer_token(retained_armc[23], captures["prefix0"]["cap_out22"], tok_pos=13, seed=823)
    gk_l23_vend = _run_gk_on_layer_token(v23_meta, captures["prefix0"]["cap_out22"], tok_pos=13, seed=823)

    # 3B. Multi-Layer Transported Perturbation & Pairwise Cross-Layer Interference Decomposition (`L59..L63 -> final_norm`):
    # Perturb primary output/value projections (`v_proj` on `L59, L63`; `out_proj` on `L60, L61, L62`) across bit-widths `3b, 4b, 5b`
    # and perturbation scales `alpha in {0.25, 0.5, 1.0, 2.0}` on both `cal (prefix0..2)` and `OOD (corpus)`!
    target_key_by_lyr = {
        59: "self_attn.v_proj",
        60: "linear_attn.out_proj",
        61: "linear_attn.out_proj",
        62: "linear_attn.out_proj",
        63: "self_attn.v_proj",
    }

    def _measure_5layer_interference(split_ctxs: list[str], bits_q: int, alpha_scale: float) -> dict[str, Any]:
        with torch.no_grad():
            # Precompute quantized weight deltas `alpha * (W_q - W_orig)`:
            deltas_w: dict[int, torch.Tensor] = {}
            for lyr_i, tk in target_key_by_lyr.items():
                w0 = retained_armc[lyr_i]["weights"][tk]
                dq, _ = _block128_quantize_dequantize_fp32_clean(w0, bits_q)
                deltas_w[lyr_i] = float(alpha_scale) * (dq - w0)

            def _fwd_subset(active_lyrs: set[int]) -> torch.Tensor:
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
                return torch.cat(outs, dim=0).to(torch.float64)

            y_ref = _fwd_subset(set())
            dy_indiv: dict[int, torch.Tensor] = {lyr_i: (_fwd_subset({lyr_i}) - y_ref) for lyr_i in range(59, 64)}
            dy_joint = _fwd_subset({59, 60, 61, 62, 63}) - y_ref

            dy_lin_sum = sum(dy_indiv.values())
            joint_sq = float(torch.sum(dy_joint * dy_joint).item())
            diag_sq = float(sum(torch.sum(v * v).item() for v in dy_indiv.values()))
            cross_sum = 0.0
            pair_cosines: dict[str, float] = {}
            for l1 in range(59, 64):
                for l2 in range(l1 + 1, 64):
                    ip = float(torch.sum(dy_indiv[l1] * dy_indiv[l2]).item())
                    cross_sum += 2.0 * ip
                    n1 = math.sqrt(max(float(torch.sum(dy_indiv[l1] ** 2).item()), 1e-30))
                    n2 = math.sqrt(max(float(torch.sum(dy_indiv[l2] ** 2).item()), 1e-30))
                    pair_cosines[f"L{l1}_L{l2}"] = round(ip / (n1 * n2), 5)

            lin_pred_sq = diag_sq + cross_sum
            nonlin_rem_rel = float(torch.norm(dy_joint - dy_lin_sum).item() / max(torch.norm(dy_joint).item(), 1e-30))
            return {
                "bits": bits_q,
                "alpha_scale": alpha_scale,
                "joint_sq_norm": round(joint_sq, 4),
                "independent_diagonal_sq_sum": round(diag_sq, 4),
                "pairwise_cross_interference_term": round(cross_sum, 4),
                "interference_ratio_joint_over_diag": round(joint_sq / max(diag_sq, 1e-30), 4),
                "first_order_superposition_rel_err": round(nonlin_rem_rel, 6),
                "linear_predicted_sq_vs_joint_sq_ratio": round(lin_pred_sq / max(joint_sq, 1e-30), 5),
                "pairwise_cosines": pair_cosines,
            }

    interference_sweep = [
        {"split": "cal_prefix012", **_measure_5layer_interference(cal_ctxs, 4, 0.25)},
        {"split": "cal_prefix012", **_measure_5layer_interference(cal_ctxs, 4, 0.5)},
        {"split": "cal_prefix012", **_measure_5layer_interference(cal_ctxs, 4, 1.0)},
        {"split": "cal_prefix012", **_measure_5layer_interference(cal_ctxs, 3, 1.0)},
        {"split": "cal_prefix012", **_measure_5layer_interference(cal_ctxs, 4, 2.0)},
        {"split": "ood_corpus356", **_measure_5layer_interference(["corpus"], 4, 1.0)},
    ]

    # 3C. 5-Arm Multi-Layer Cross-Operator Repair & Budget Allocation on `L59 v_proj + L63 v_proj`
    #     under a Fixed Total Repair Budget (`total_rank_units = 48` INT8 rank units = `~295 KB` across the pair!):
    wv59_orig = retained_armc[59]["weights"]["self_attn.v_proj"].numpy().astype(np.float64)
    wv63_orig = retained_armc[63]["weights"]["self_attn.v_proj"].numpy().astype(np.float64)
    b59_4 = pack_wrpr_container(wv59_orig, base_bits=4, repair_kind="none", block_size=128)
    b63_4 = pack_wrpr_container(wv63_orig, base_bits=4, repair_kind="none", block_size=128)
    wv59_q4, _, _ = cold_unpack_wrpr_container(b59_4)
    wv63_q4, _, _ = cold_unpack_wrpr_container(b63_4)
    e59 = wv59_orig - wv59_q4
    e63 = wv63_orig - wv63_q4

    # Measure true downstream `final_norm` VJP sensitivity of `L59 v_proj` vs `L63 v_proj` on `cal_ctxs`!
    gen_ml = torch.Generator().manual_seed(20261263)
    w59_req = retained_armc[59]["weights"]["self_attn.v_proj"].clone().requires_grad_(True)
    w63_req = retained_armc[63]["weights"]["self_attn.v_proj"].clone().requires_grad_(True)
    g59_ds = np.zeros(1024, dtype=np.float64)
    g63_ds = np.zeros(1024, dtype=np.float64)
    for _ in range(4):
        if w59_req.grad is not None:
            w59_req.grad.zero_()
        if w63_req.grad is not None:
            w63_req.grad.zero_()
        l_ds = torch.tensor(0.0, dtype=torch.float32)
        for c_nm in cal_ctxs:
            hc = saved_inputs[59][c_nm]
            for lyr_i in range(59, 64):
                md_i = retained_armc[lyr_i]
                pm_i = dict(md_i["weights"])
                if lyr_i == 59:
                    pm_i["self_attn.v_proj"] = w59_req
                elif lyr_i == 63:
                    pm_i["self_attn.v_proj"] = w63_req
                fn_i = _forward_attn_layer if md_i["kind"] == "attn" else _forward_gdn_layer
                hc, _ = fn_i(hc, md_i, pm_i, mode="full")
            yn = _rms_norm_pt(hc, final_norm_w)
            rad = torch.randint(0, 2, yn.shape, generator=gen_ml, dtype=torch.float32) * 2.0 - 1.0
            l_ds = l_ds + (yn * rad).sum()
        l_ds.backward()
        assert w59_req.grad is not None and w63_req.grad is not None
        g59_ds += w59_req.grad.to(torch.float64).pow(2).mean(dim=1).numpy() / 4.0
        g63_ds += w63_req.grad.to(torch.float64).pow(2).mean(dim=1).numpy() / 4.0

    with torch.no_grad():
        u59_cal = (
            torch.cat([_rms_norm_pt(saved_inputs[59][c], retained_armc[59]["ln_in"]).reshape(-1, 5120) for c in cal_ctxs], dim=0)
            .numpy()
            .astype(np.float64)
        )
        u63_cal = (
            torch.cat([_rms_norm_pt(saved_inputs[63][c], retained_armc[63]["ln_in"]).reshape(-1, 5120) for c in cal_ctxs], dim=0)
            .numpy()
            .astype(np.float64)
        )

    def _make_metrics(row_g: np.ndarray, u_c: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        rs = np.sqrt(row_g + 0.05 * max(float(np.mean(row_g)), 1e-30))
        cx = (u_c.T @ u_c) / float(u_c.shape[0])
        lam = 0.05 * max(float(np.trace(cx) / 5120.0), 1e-30)
        ev, evec = np.linalg.eigh(cx)
        ed = np.sqrt(np.maximum(ev, 0.0) + lam)
        return np.diag(rs), np.diag(1.0 / rs), (evec * ed[None, :]) @ evec.T, (evec * (1.0 / ed)[None, :]) @ evec.T

    g59_sq, g59_inv, cx59_sq, cx59_inv = _make_metrics(g59_ds, u59_cal)
    g63_sq, g63_inv, cx63_sq, cx63_inv = _make_metrics(g63_ds, u63_cal)

    # Optimal rank split `(r59 + r63 = 48)` by merging downstream task-weighted singular values of `e59` and `e63`!
    sv59_ds = np.linalg.svd(g59_sq @ e59 @ cx59_sq, compute_uv=False)
    sv63_ds = np.linalg.svd(g63_sq @ e63 @ cx63_sq, compute_uv=False)
    merged_tags = sorted([(float(v), 59) for v in sv59_ds[:48]] + [(float(v), 63) for v in sv63_ds[:48]], reverse=True)[
        :48
    ]
    r59_opt = max(4, min(44, sum(1 for _, l_t in merged_tags if l_t == 59)))
    r63_opt = 48 - r59_opt

    # Arm 1: Base 4b (`0` repair bytes)
    # Arm 2: Independent Local Unweighted Frobenius SVD (`r59 = 24, r63 = 24`, `2,995,219 * 2` bytes)
    bl59_frob24 = pack_wrpr_container(wv59_orig, 4, "frob_lowrank", rank_r=24, block_size=128)
    bl63_frob24 = pack_wrpr_container(wv63_orig, 4, "frob_lowrank", rank_r=24, block_size=128)
    w59_frob24, _, _ = cold_unpack_wrpr_container(bl59_frob24)
    w63_frob24, _, _ = cold_unpack_wrpr_container(bl63_frob24)

    # Arm 3: Equal-Split Downstream-Task SVD (`r59 = 24, r63 = 24`)
    bl59_eq24 = pack_wrpr_container(wv59_orig, 4, "task_lowrank", 24, 0, g59_sq, g59_inv, cx59_sq, cx59_inv, 128)
    bl63_eq24 = pack_wrpr_container(wv63_orig, 4, "task_lowrank", 24, 0, g63_sq, g63_inv, cx63_sq, cx63_inv, 128)
    w59_eq24, _, _ = cold_unpack_wrpr_container(bl59_eq24)
    w63_eq24, _, _ = cold_unpack_wrpr_container(bl63_eq24)

    # Arm 4: Downstream-Pullback Jointly Allocated Rank Split (`r59_opt, r63_opt`, `r59_opt + r63_opt == 48`, IDENTICAL total bytes!)
    bl59_jnt = pack_wrpr_container(wv59_orig, 4, "task_lowrank", r59_opt, 0, g59_sq, g59_inv, cx59_sq, cx59_inv, 128)
    bl63_jnt = pack_wrpr_container(wv63_orig, 4, "task_lowrank", r63_opt, 0, g63_sq, g63_inv, cx63_sq, cx63_inv, 128)
    w59_jnt, _, _ = cold_unpack_wrpr_container(bl59_jnt)
    w63_jnt, _, _ = cold_unpack_wrpr_container(bl63_jnt)

    # Arm 5: Shared Right-Subspace Multi-Layer Basis `V_shared in INT8[r_sh, 5120]` + Two Left Factors `U59, U63 in INT8[1024, r_sh]`!
    # Notice `1 * (5120 * r_sh) + 2 * (1024 * r_sh) = 7168 * r_sh` bytes vs `2 * (6144 * 24) = 294,912` bytes ->
    # at the EXACT same byte budget (`<= 294,912` repair bytes), sharing `V_shared` affords rank `r_sh = 40` on BOTH layers (`7174 * 40 = 286,960 B < 294,912 B`)!
    r_sh = 40
    u_cat_cal = 0.5 * (cx59_sq + cx63_sq)
    u_cat_inv = np.linalg.inv(u_cat_cal)
    stacked_err = np.vstack([g59_sq @ e59, g63_sq @ e63]) @ u_cat_cal  # [2048, 5120]
    u_st, s_st, vt_st = np.linalg.svd(stacked_err, full_matrices=False)
    s_st_sq = np.sqrt(np.maximum(s_st[:r_sh], 0.0))
    v_sh_f = (vt_st[:r_sh, :] * s_st_sq[:, None]) @ u_cat_inv  # [40, 5120]
    u59_sh_f = g59_inv @ (u_st[:1024, :r_sh] * s_st_sq[None, :])
    u63_sh_f = g63_inv @ (u_st[1024:, :r_sh] * s_st_sq[None, :])
    # Quantize `V_shared`, `U59`, `U63` to INT8 + FP16 scales and charge every single byte:
    sc_vsh = (np.maximum(np.max(np.abs(v_sh_f), axis=1), 1e-12) / 127.0).astype(np.float16)
    qv_sh = np.clip(np.round(v_sh_f / sc_vsh.astype(np.float64)[:, None]), -127, 127).astype(np.int8)
    sc_u59 = (np.maximum(np.max(np.abs(u59_sh_f), axis=0), 1e-12) / 127.0).astype(np.float16)
    qu59 = np.clip(np.round(u59_sh_f / sc_u59.astype(np.float64)[None, :]), -127, 127).astype(np.int8)
    sc_u63 = (np.maximum(np.max(np.abs(u63_sh_f), axis=0), 1e-12) / 127.0).astype(np.float16)
    qu63 = np.clip(np.round(u63_sh_f / sc_u63.astype(np.float64)[None, :]), -127, 127).astype(np.int8)
    shared_total_bytes = (
        len(b59_4)
        + len(b63_4)
        + 16
        + sc_vsh.nbytes
        + qv_sh.nbytes
        + sc_u59.nbytes
        + qu59.nbytes
        + sc_u63.nbytes
        + qu63.nbytes
    )
    v_sh_deq = qv_sh.astype(np.float64) * sc_vsh.astype(np.float64)[:, None]
    w59_shared = wv59_q4 + (qu59.astype(np.float64) * sc_u59.astype(np.float64)[None, :]) @ v_sh_deq
    w63_shared = wv63_q4 + (qu63.astype(np.float64) * sc_u63.astype(np.float64)[None, :]) @ v_sh_deq

    # Arm 6: Sequential Layer-by-Layer Compensation (fit `L63` repair on outputs produced AFTER `w59_jnt` quantization!):
    with torch.no_grad():
        cal_in63_seq = []
        for c_nm in cal_ctxs:
            hc = saved_inputs[59][c_nm]
            for lyr_i in range(59, 63):
                md_i = retained_armc[lyr_i]
                pm_i = dict(md_i["weights"])
                if lyr_i == 59:
                    pm_i["self_attn.v_proj"] = torch.from_numpy(w59_jnt.astype(np.float32))
                fn_i = _forward_attn_layer if md_i["kind"] == "attn" else _forward_gdn_layer
                hc, _ = fn_i(hc, md_i, pm_i, mode="full")
            cal_in63_seq.append(hc)
        u63_seq_cal = (
            torch.cat([_rms_norm_pt(x, retained_armc[63]["ln_in"]).reshape(-1, 5120) for x in cal_in63_seq], dim=0)
            .numpy()
            .astype(np.float64)
        )
    _, _, cx63_seq_sq, cx63_seq_inv = _make_metrics(g63_ds, u63_seq_cal)
    bl63_seq = pack_wrpr_container(wv63_orig, 4, "task_lowrank", r63_opt, 0, g63_sq, g63_inv, cx63_seq_sq, cx63_seq_inv, 128)
    w63_seq, _, _ = cold_unpack_wrpr_container(bl63_seq)

    # Evaluate all 6 multi-layer arms on Held-Out `402` tokens (`final_norm` relative L2 AND `lm_head` logit KL!):
    multilayer_repair_arms = []
    with torch.no_grad():
        lg_ref_ml = _chunked_lm_head_logits_fp32(h_ref_402, lm_head_bf16)
        for arm_nm, tot_b, rk_desc, w59_c, w63_c in (
            ("1_Base_Uniform4b_NoRepair", len(b59_4) + len(b63_4), "r=(0,0)", wv59_q4, wv63_q4),
            ("2_Independent_Local_Frobenius_SVD", len(bl59_frob24) + len(bl63_frob24), "r=(24,24)_frob", w59_frob24, w63_frob24),
            ("3_EqualSplit_Downstream_Task_WRPR", len(bl59_eq24) + len(bl63_eq24), "r=(24,24)_task", w59_eq24, w63_eq24),
            ("4_Downstream_Pullback_JointAlloc_WRPR", len(bl59_jnt) + len(bl63_jnt), f"r=({r59_opt},{r63_opt})_joint", w59_jnt, w63_jnt),
            ("5_Sequential_LayerByLayer_Compensated_WRPR", len(bl59_jnt) + len(bl63_seq), f"r=({r59_opt},{r63_opt})_seq", w59_jnt, w63_seq),
            ("6_Shared_RightSubspace_MultiLayer_r40", shared_total_bytes, "r_shared=40", w59_shared, w63_shared),
        ):
            h_arm = _run_l59_to_63_normed(w59_c, w63_c)
            h_rel = float((h_arm - h_ref_402).norm().item() / max(h_ref_402.norm().item(), 1e-12))
            kl_st = _logit_kl_and_top1_agreement(lg_ref_ml, _chunked_lm_head_logits_fp32(h_arm, lm_head_bf16))
            multilayer_repair_arms.append(
                {
                    "arm": arm_nm,
                    "total_serialized_bytes": int(tot_b),
                    "rank_allocation": rk_desc,
                    "heldout_402tok_final_norm_rel_l2": round(h_rel, 6),
                    "heldout_402tok_lm_head_mean_kl_nats": round(kl_st["mean_kl_nats"], 6),
                    "heldout_402tok_lm_head_p95_kl_nats": round(kl_st["p95_kl_nats"], 6),
                    "heldout_402tok_top1_agreement": round(kl_st["top1_argmax_agreement"], 6),
                }
            )
        del lg_ref_ml

    return {
        "readonly_provenance_and_causal_propagation": {
            "armc_manifest_sha256": arm_c.manifest_sha256,
            "vendor_shards_inspected": ["model-00007-of-00018.safetensors", "model-00018-of-00018.safetensors"],
            "production_weights_or_serving_modified": False,
            "volumes_symlinks_dereferenced": False,
            "armc_l24_to_l63_propagation_wall_s": round(prop_wall_s, 3),
            "l63_final_norm_vs_metal_dump_prefix98_rel_l2": round(l63_pref_rel_l2, 6),
            "l63_final_norm_vs_metal_dump_corpus356_rel_l2": round(l63_corp_rel_l2, 6),
        },
        "sensitivity_router_forced_probe_atlas_1": {
            "native_mtp_fc_prefusion_qualification": {
                "raw_pre_fc_norm_embedding_mean": round(float(raw_pre_emb.mean().item()), 6),
                "raw_pre_fc_norm_hidden_mean": round(float(raw_pre_hid.mean().item()), 6),
                "raw_mtp_norm_mean": round(float(raw_mtp_norm.mean().item()), 6),
                "mtp_fc_shape": list(mtp_fc_w.shape),
                "intra_prefix_valid_pairs": sum(int(x.shape[1]) for x in mtp_prefused_prefixes),
                "corpus_valid_pairs": int(mtp_prefused_corpus.shape[1]),
                "self_certified_best_variant": {
                    "concat_order": best_mtp_variant[0],
                    "hidden_source": best_mtp_variant[1],
                    "tok_t_plus_2_nll_nats": round(best_mtp_nll, 6),
                },
                "raw_h63_bypass_tok_t_plus_2_nll_nats": round(bypass_nll, 6),
                "raw_h63_bypass_tok_t_plus_2_top1_acc": round(bypass_acc1, 6),
                "order_and_source_probe_grid": mtp_order_probe_rows,
                "mtp0_native_prefused_vs_raw_h63_bypass_routing": {
                    "native_prefused": forced_boundaries[-1],
                    "raw_h63_bypass_control": mtp_bypass_ctrl,
                },
            },
            "forced_vjp_14boundary_counterfactual_atlas": forced_boundaries,
            "abstaining_gdn_swiglu_counterfactual_max_corpus_gain_x": round(
                max(r["corpus_356tok_forced_gain_x"] for r in forced_boundaries if r["arch_family"] in ("GDN", "SwiGLU")),
                4,
            ),
            "full_attn_counterfactual_geomean_corpus_gain_x": round(
                float(
                    np.exp(
                        np.mean(
                            [
                                math.log(r["corpus_356tok_forced_gain_x"])
                                for r in forced_boundaries
                                if r["arch_family"] == "FullAttn"
                            ]
                        )
                    )
                ),
                4,
            ),
            "router_7gate_disjoint_benchmark": router_benchmark,
        },
        "qwen38_late_attn_wrpr_readonly_1": {
            "l23_vendor_wrpr_v1_exact_reverification": {
                k: v for k, v in l23_v1_recheck.items() if not k.startswith("_")
            },
            "late_band_and_mtp_wrpr_v2_atlas": late_wrpr_clean,
            "l59_rank_precision_calsize_damping_ablations": l59_ablations,
            "l59_vproj_factorized_vs_rematerialized_execution_356tok": {
                "factorized_apply_ms": round(fac_vproj_ms, 4),
                "rematerialize_plus_dense_apply_ms": round(remat_vproj_ms, 4),
                "factorized_speedup_vs_rematerialize_x": round(remat_vproj_ms / max(fac_vproj_ms, 1e-9), 3),
                "base_deq_plus_factor_bytes_read": 4 * (1024 * 5120 + 1024 * 32 + 32 * 5120),
                "extra_factor_traffic_pct": round(100.0 * (1024 * 32 + 32 * 5120) / (1024 * 5120), 3),
                "max_fp32_output_diff": fac_parity_err,
            },
            "downstream_l59_to_l63_lm_head_402tok_logit_kl": {
                "tokens_evaluated": 402,
                "vocab_v_live": V_LIVE,
                "vproj_4bit_plain": kl_4b,
                "vproj_4bit_plus_cold_wrpr_r32": kl_wrpr,
                "vproj_5bit_plain": kl_5b,
                "wrpr_logit_kl_reduction_vs_4b_x": round(
                    kl_4b["mean_kl_nats"] / max(kl_wrpr["mean_kl_nats"], 1e-12), 4
                ),
                "wrpr_beats_5bit_on_downstream_logit_kl": bool(kl_wrpr["mean_kl_nats"] < kl_5b["mean_kl_nats"]),
            },
        },
        "multilayer_residual_interference_0": {
            "homogeneous_armc_late_chain_l58_to_l63_twosided_gk_svd": late_chain_svd_rows,
            "late_chain_interlayer_principal_angles": principal_angles_late,
            "multi_context_and_token_position_gk_audit": multi_ctx_tok_rows,
            "l23_homogeneous_armc_vs_vendor_bf16_gk_comparison": {
                "armc_l23_top6_sv": [round(x, 6) for x in gk_l23_armc["singular_values"]],
                "armc_l23_max_fwd_res": gk_l23_armc["max_rel_forward_residual"],
                "armc_l23_max_adj_res": gk_l23_armc["max_rel_adjoint_residual"],
                "vendor_l23_top6_sv": [round(x, 6) for x in gk_l23_vend["singular_values"]],
                "vendor_l23_max_fwd_res": gk_l23_vend["max_rel_forward_residual"],
                "vendor_l23_max_adj_res": gk_l23_vend["max_rel_adjoint_residual"],
            },
            "five_layer_l59_to_l63_interference_and_linearity_sweep": interference_sweep,
            "multilayer_cross_operator_repair_6arm_comparison": multilayer_repair_arms,
        },
    }
