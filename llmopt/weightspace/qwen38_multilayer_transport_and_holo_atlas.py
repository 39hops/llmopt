r"""Phase L `§§1, 4, 6, 7, 8`:
Strictly read-only multi-layer mathematical qualification on retained `Qwen3.8-27B`
artifacts (`~/qwen_vendor_shards/1d4bf0f2/model-{00007,00018}-of-00018.safetensors`,
`~/qwen_whole0t/C/` all 64 layers `0..63`, `logs/qwen_layer_restore/dump/`,
`logs/qwen_head_restore/dump/`, and `logs/qwen_mlp/dump/` — `0` production edits,
`0` downloads, `0` host-path leaks):

  1. Expanded Vendor & Arm-C Reconstructed-Forward Parity (`§1` + `§6`):
     Both max per-context AND max per-token relative-L2 error across all `454` real tokens.
  2. All-64-Layer (`496` tower projections) Tier-0 Weight-Norm `KL(w || q_W)` Census +
     8-Layer / 10-Boundary 3-Tier Diagnostic Cascade (`Tier-0 -> Tier-1 -> Tier-2 4-VJP`),
     calibration token-count sweep (`14, 52, 98`), math/code/reason vs chat/know MLP regime
     sensitivity, and cold `WRPR\x01` task-weighted low-rank residual repair on `L23 v_proj`.
  3. `INTERLAYER-SINGULAR-SUBSPACE-TRANSPORT-0` (`§7`):
     Converged Block Subspace Rayleigh-Ritz SVD (`top-6` strictly descending singular values,
     residual `<= 1e-10`, orthogonality `<= 1e-13`, dense control + multi-seed/iter audit)
     across the 6-layer causal chain `L22 -> L23 -> L24 -> L25 -> L26 -> L27`, principal
     angles `theta_k(U_l, V_{l+1})`, and recursive downstream pullback `G_22 = J_22^T G_23 J_22`.
  4. `QWEN38-HOLOMORPHIC-COMPLEX-STEP-ATLAS-1` (`§8`):
     All `7` contexts, early/mid/final & cross-token causal perturbations, `5` direction
     classes (incl. radial `x/||x||`), `10` sub-operator boundaries + `L22 -> L23`, complex
     branch/pole breakdown sweep, and wall-clock JVP vs VJP vs complex-step accounting.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from llmopt.lab.qcodec import decode_entry
from llmopt.weightspace.amgm_butterfly_and_qwen38_parity import (
    _apply_partial_rope_pt,
    _block128_quantize_dequantize_fp32_clean,
    _holo_l2_norm_np,
    _holo_partial_rope_np,
    _holo_rms_norm_np,
    _holo_sigmoid_np,
    _holo_silu_np,
    _holo_softplus_np,
    _l2_norm_pt,
    _nonholo_naive_rms_norm_np,
    _rms_norm_pt,
)
from llmopt.weightspace.kl_puiseux_and_lean_l import (
    compute_sensitivity_kl_diagnostics,
    solve_exact_discrete_bit_allocation_dp,
)
from llmopt.weightspace.structural_recovery_and_portfolio import (
    cold_unpack_wrpr_container,
    pack_wrpr_container,
)

FULL_ATTN_LAYERS = {3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51, 55, 59, 63}


class _ReadOnlyArmCReader:
    """Strictly read-only random-access tensor decoder for `WHOLE-0T` Arm `C`."""

    def __init__(self, arm_dir: Path) -> None:
        self.arm_dir = arm_dir
        mb = (arm_dir / "manifest.json").read_bytes()
        self.manifest_sha256 = hashlib.sha256(mb).hexdigest()
        self.manifest: dict[str, dict[str, Any]] = json.loads(mb)

    def read_fp32(self, key: str, apply_norm_shift: bool = False) -> np.ndarray:
        e = self.manifest[key]
        sh_path = self.arm_dir / (e["shard"] + ".bin")
        with sh_path.open("rb") as fh:
            fh.seek(int(e["off"]))
            buf = fh.read(int(e["len"]))
        if e["codec"] == "raw" and e.get("dtype") == "F32":
            arr = np.frombuffer(buf, dtype=np.float32).reshape(e["shape"]).copy()
        else:
            arr = decode_entry(buf, e).astype(np.float32)
        if apply_norm_shift:
            arr = arr + np.float32(1.0)
        return arr


def _gini_coeff(vals: np.ndarray) -> float:
    x = np.sort(np.maximum(np.asarray(vals, dtype=np.float64), 0.0))
    n = len(x)
    s = float(np.sum(x))
    if n <= 1 or s <= 1e-30:
        return 0.0
    idx = np.arange(1, n + 1, dtype=np.float64)
    return float((2.0 * np.sum(idx * x)) / (n * s) - (n + 1.0) / n)


def _load_gdn_layer_dict_armc(arm: _ReadOnlyArmCReader, lyr: int) -> dict[str, Any]:
    p = f"model.language_model.layers.{lyr}"
    return {
        "kind": "gdn",
        "ln_in": torch.from_numpy(arm.read_fp32(f"{p}.input_layernorm.weight", apply_norm_shift=True)),
        "ln_post": torch.from_numpy(arm.read_fp32(f"{p}.post_attention_layernorm.weight", apply_norm_shift=True)),
        "conv1d": torch.from_numpy(arm.read_fp32(f"{p}.linear_attn.conv1d.weight")),
        "dt_bias": torch.from_numpy(arm.read_fp32(f"{p}.linear_attn.dt_bias")),
        "A_log": torch.from_numpy(arm.read_fp32(f"{p}.linear_attn.A_log")),
        "norm": torch.from_numpy(arm.read_fp32(f"{p}.linear_attn.norm.weight")),
        "weights": {
            "linear_attn.in_proj_qkv": torch.from_numpy(arm.read_fp32(f"{p}.linear_attn.in_proj_qkv.weight")),
            "linear_attn.in_proj_z": torch.from_numpy(arm.read_fp32(f"{p}.linear_attn.in_proj_z.weight")),
            "linear_attn.in_proj_a": torch.from_numpy(arm.read_fp32(f"{p}.linear_attn.in_proj_a.weight")),
            "linear_attn.in_proj_b": torch.from_numpy(arm.read_fp32(f"{p}.linear_attn.in_proj_b.weight")),
            "linear_attn.out_proj": torch.from_numpy(arm.read_fp32(f"{p}.linear_attn.out_proj.weight")),
            "mlp.gate_proj": torch.from_numpy(arm.read_fp32(f"{p}.mlp.gate_proj.weight")),
            "mlp.up_proj": torch.from_numpy(arm.read_fp32(f"{p}.mlp.up_proj.weight")),
            "mlp.down_proj": torch.from_numpy(arm.read_fp32(f"{p}.mlp.down_proj.weight")),
        },
    }


def _load_attn_layer_dict_armc(arm: _ReadOnlyArmCReader, lyr: int) -> dict[str, Any]:
    p = f"model.language_model.layers.{lyr}"
    return {
        "kind": "attn",
        "ln_in": torch.from_numpy(arm.read_fp32(f"{p}.input_layernorm.weight", apply_norm_shift=True)),
        "ln_post": torch.from_numpy(arm.read_fp32(f"{p}.post_attention_layernorm.weight", apply_norm_shift=True)),
        "q_norm": torch.from_numpy(arm.read_fp32(f"{p}.self_attn.q_norm.weight", apply_norm_shift=True)),
        "k_norm": torch.from_numpy(arm.read_fp32(f"{p}.self_attn.k_norm.weight", apply_norm_shift=True)),
        "weights": {
            "self_attn.q_proj": torch.from_numpy(arm.read_fp32(f"{p}.self_attn.q_proj.weight")),
            "self_attn.k_proj": torch.from_numpy(arm.read_fp32(f"{p}.self_attn.k_proj.weight")),
            "self_attn.v_proj": torch.from_numpy(arm.read_fp32(f"{p}.self_attn.v_proj.weight")),
            "self_attn.o_proj": torch.from_numpy(arm.read_fp32(f"{p}.self_attn.o_proj.weight")),
            "mlp.gate_proj": torch.from_numpy(arm.read_fp32(f"{p}.mlp.gate_proj.weight")),
            "mlp.up_proj": torch.from_numpy(arm.read_fp32(f"{p}.mlp.up_proj.weight")),
            "mlp.down_proj": torch.from_numpy(arm.read_fp32(f"{p}.mlp.down_proj.weight")),
        },
    }


def _forward_gdn_layer(
    x_seq: torch.Tensor,
    meta: dict[str, Any],
    pm: dict[str, torch.Tensor],
    mode: str = "full",
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    dt = x_seq.dtype
    u_in = _rms_norm_pt(x_seq, meta["ln_in"].to(dt))
    b, s, _ = u_in.shape
    hk, dk, hv, dv = 16, 128, 48, 128
    dqkv = 2 * hk * dk + hv * dv
    qkv_pre = (u_in @ pm["linear_attn.in_proj_qkv"].to(dt).T).transpose(1, 2)
    conv_w = meta["conv1d"].to(dt)
    if conv_w.ndim == 2:
        conv_w = conv_w[:, None, :]
    qkv_c = F.silu(F.conv1d(F.pad(qkv_pre, (3, 0)), conv_w, groups=dqkv)).transpose(1, 2)
    q = _l2_norm_pt(qkv_c[..., : hk * dk].view(b, s, hk, dk)) / math.sqrt(dk)
    k = _l2_norm_pt(qkv_c[..., hk * dk : 2 * hk * dk].view(b, s, hk, dk))
    v = qkv_c[..., 2 * hk * dk :].view(b, s, hv, dv)
    z = (u_in @ pm["linear_attn.in_proj_z"].to(dt).T).view(b, s, hv, dv)
    beta = torch.sigmoid(u_in @ pm["linear_attn.in_proj_b"].to(dt).T)
    abase = torch.exp(meta["A_log"].to(dt))
    gg = torch.exp(
        -abase[None, None, :]
        * F.softplus((u_in @ pm["linear_attn.in_proj_a"].to(dt).T) + meta["dt_bias"].to(dt)[None, None, :])
    )
    st = torch.zeros((b, 48, 128, 128), dtype=dt)
    ys = []
    for t in range(s):
        st = gg[:, t, :, None, None] * st
        kt = k[:, t].repeat_interleave(3, dim=1)
        qt = q[:, t].repeat_interleave(3, dim=1)
        mem = torch.einsum("bhvk,bhk->bhv", st, kt)
        st = st + torch.einsum("bhv,bhk->bhvk", beta[:, t, :, None] * (v[:, t] - mem), kt)
        ys.append(torch.einsum("bhvk,bhk->bhv", st, qt))
    pre_out = (F.silu(z) * _rms_norm_pt(torch.stack(ys, dim=1), meta["norm"].to(dt))).reshape(b, s, hv * dv)
    y_gdn = pre_out @ pm["linear_attn.out_proj"].to(dt).T
    if mode == "gdn_only":
        return y_gdn, {"u_in": u_in, "pre_out": pre_out}
    h_mid = x_seq + y_gdn
    u_mlp = _rms_norm_pt(h_mid, meta["ln_post"].to(dt))
    pre_down = F.silu(u_mlp @ pm["mlp.gate_proj"].to(dt).T) * (u_mlp @ pm["mlp.up_proj"].to(dt).T)
    y_mlp = pre_down @ pm["mlp.down_proj"].to(dt).T
    if mode == "swiglu_only":
        return y_mlp, {"u_in": u_in, "pre_out": pre_out, "u_mlp": u_mlp, "pre_down": pre_down}
    return h_mid + y_mlp, {"u_in": u_in, "pre_out": pre_out, "u_mlp": u_mlp, "pre_down": pre_down}


def _forward_attn_layer(
    x_seq: torch.Tensor,
    meta: dict[str, Any],
    pm: dict[str, torch.Tensor],
    mode: str = "full",
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    dt = x_seq.dtype
    u_in = _rms_norm_pt(x_seq, meta["ln_in"].to(dt))
    b, s, _ = u_in.shape
    pos = torch.arange(s, dtype=dt)[None, :]
    cmask = torch.triu(torch.ones((s, s), dtype=torch.bool), diagonal=1)
    hq, hkv, dh = 24, 4, 256
    qg = (u_in @ pm["self_attn.q_proj"].to(dt).T).view(b, s, hq, 2 * dh)
    qr, gate = qg[..., :dh], qg[..., dh:]
    kr = (u_in @ pm["self_attn.k_proj"].to(dt).T).view(b, s, hkv, dh)
    v = (u_in @ pm["self_attn.v_proj"].to(dt).T).view(b, s, hkv, dh)
    q = _apply_partial_rope_pt(_rms_norm_pt(qr, meta["q_norm"].to(dt)), pos)
    k = _apply_partial_rope_pt(_rms_norm_pt(kr, meta["k_norm"].to(dt)), pos)
    sc = (torch.einsum("bshd,bthd->bhst", q, k.repeat_interleave(6, dim=2)) / math.sqrt(dh)).masked_fill(
        cmask[None, None], -1e30
    )
    ctx = torch.einsum("bhst,bthd->bshd", torch.softmax(sc, dim=-1), v.repeat_interleave(6, dim=2))
    pre_o = (ctx * torch.sigmoid(gate)).reshape(b, s, hq * dh)
    y_attn = pre_o @ pm["self_attn.o_proj"].to(dt).T
    if mode == "attn_only":
        return y_attn, {"u_in": u_in, "pre_o": pre_o}
    h_mid = x_seq + y_attn
    u_mlp = _rms_norm_pt(h_mid, meta["ln_post"].to(dt))
    pre_down = F.silu(u_mlp @ pm["mlp.gate_proj"].to(dt).T) * (u_mlp @ pm["mlp.up_proj"].to(dt).T)
    y_mlp = pre_down @ pm["mlp.down_proj"].to(dt).T
    if mode == "swiglu_only":
        return y_mlp, {"u_in": u_in, "pre_o": pre_o, "u_mlp": u_mlp, "pre_down": pre_down}
    return h_mid + y_mlp, {"u_in": u_in, "pre_o": pre_o, "u_mlp": u_mlp, "pre_down": pre_down}


def _build_semantic_slices_generic(
    weights_map: dict[str, torch.Tensor],
    active_keys: list[str],
    is_gdn: bool,
) -> list[tuple[str, str, torch.Tensor]]:
    slices: list[tuple[str, str, torch.Tensor]] = []
    for k in active_keys:
        rows = int(weights_map[k].shape[0])
        if not is_gdn and k == "self_attn.q_proj":
            raw_idx = torch.cat([torch.arange(h * 512, h * 512 + 256) for h in range(24)])
            gate_idx = torch.cat([torch.arange(h * 512 + 256, h * 512 + 512) for h in range(24)])
            for r0 in range(0, 6144, 512):
                slices.append((k, "q_raw", raw_idx[r0 : r0 + 512]))
            for r0 in range(0, 6144, 512):
                slices.append((k, "q_gate", gate_idx[r0 : r0 + 512]))
        elif is_gdn and k == "linear_attn.in_proj_qkv":
            for role, a0, a1 in (("gdn_q", 0, 2048), ("gdn_k", 2048, 4096), ("gdn_v", 4096, 10240)):
                for r0 in range(a0, a1, 512):
                    slices.append((k, role, torch.arange(r0, min(r0 + 512, a1))))
        else:
            role = k.split(".")[-1]
            for r0 in range(0, rows, 512):
                slices.append((k, role, torch.arange(r0, min(r0 + 512, rows))))
    return slices


def converged_block_subspace_svd(
    jvp_fn: Any,
    vjp_fn: Any,
    dim: int,
    k_top: int = 6,
    block_b: int = 10,
    n_iters: int = 16,
    seed: int = 20261212,
    batch_jvp_fn: Any | None = None,
    batch_vjp_fn: Any | None = None,
) -> dict[str, Any]:
    """Converged Rayleigh-Ritz Block Subspace Iteration (`b >= k = 6`, full QR
    reorthogonalization + `b x b` dense SVD projection every step) replacing 10-step
    deflation, with explicit descending-order, residual `||J v_i - sigma_i u_i||_2 / sigma_i`,
    and left/right orthonormality certificates! Supports batched `[dim, B] -> [dim, B]`
    `batch_jvp_fn` / `batch_vjp_fn` to stream large layer weights once per iteration."""
    rng = np.random.default_rng(seed)
    v_mat, _ = np.linalg.qr(rng.standard_normal((dim, block_b)))  # [dim, b]

    def _apply_j(mat: np.ndarray) -> np.ndarray:
        if batch_jvp_fn is not None:
            return batch_jvp_fn(mat)
        return np.column_stack([jvp_fn(mat[:, j]) for j in range(mat.shape[1])])

    def _apply_jt(mat: np.ndarray) -> np.ndarray:
        if batch_vjp_fn is not None:
            return batch_vjp_fn(mat)
        return np.column_stack([vjp_fn(mat[:, j]) for j in range(mat.shape[1])])

    for _ in range(n_iters):
        # Apply J to all b columns in one batched pass: W = J V [dim, b]
        w_mat = _apply_j(v_mat)
        q_u, _ = np.linalg.qr(w_mat)  # orthonormal left basis [dim, b]

        # Apply J^T to all b columns of Q_u in one batched pass: Z = J^T Q_u [dim, b]
        z_mat = _apply_jt(q_u)
        q_v, r_v = np.linalg.qr(z_mat)
        # Small b x b SVD of R_v^T = Q_u^T J Q_v:
        _, _, vt_sm = np.linalg.svd(r_v.T, full_matrices=False)
        v_mat = q_v @ vt_sm.T

    # Final exact Rayleigh-Ritz extraction + batched residual verification:
    w_final = _apply_j(v_mat)
    q_uf, r_wf = np.linalg.qr(w_final)
    u_r, s_r, vt_r = np.linalg.svd(r_wf, full_matrices=False)
    u_top = (q_uf @ u_r)[:, :k_top]
    v_top = (v_mat @ vt_r.T)[:, :k_top]
    sig_top = s_r[:k_top]

    # Independently check true J v_i - sigma_i u_i and J^T u_i - sigma_i v_i residuals!
    jv_top = _apply_j(v_top)
    jtu_top = _apply_jt(u_top)
    j_res = [
        float(np.linalg.norm(jv_top[:, i] - sig_top[i] * u_top[:, i]) / max(float(sig_top[i]), 1e-18))
        for i in range(k_top)
    ]
    jt_res = [
        float(np.linalg.norm(jtu_top[:, i] - sig_top[i] * v_top[:, i]) / max(float(sig_top[i]), 1e-18))
        for i in range(k_top)
    ]

    u_orth_err = float(np.linalg.norm(u_top.T @ u_top - np.eye(k_top), "fro"))
    v_orth_err = float(np.linalg.norm(v_top.T @ v_top - np.eye(k_top), "fro"))
    strictly_descending = bool(all(sig_top[i] >= sig_top[i + 1] - 1e-14 for i in range(k_top - 1)))

    return {
        "singular_values": [float(x) for x in sig_top],
        "strictly_descending": strictly_descending,
        "max_rel_forward_residual": max(j_res),
        "max_rel_adjoint_residual": max(jt_res),
        "left_orthonormality_frob_err": u_orth_err,
        "right_orthonormality_frob_err": v_orth_err,
        "U": u_top,
        "V": v_top,
    }


def run_qwen38_multilayer_kl_transport_and_holomorphic_suite(repo_root: Path) -> dict[str, Any]:
    """Execute the complete strictly read-only Phase L Qwen3.8-27B mathematical suite."""
    from safetensors import safe_open

    home = Path.home()
    vendor_dir = Path(os.environ.get("QWEN_VENDOR_SHARDS_DIR", str(home / "qwen_vendor_shards" / "1d4bf0f2")))
    armc_dir = Path(os.environ.get("QWEN_WHOLE0T_ARM_C_DIR", str(home / "qwen_whole0t" / "C")))
    shard7_path = vendor_dir / "model-00007-of-00018.safetensors"
    shard18_path = vendor_dir / "model-00018-of-00018.safetensors"
    dump_layer = repo_root / "logs" / "qwen_layer_restore" / "dump"
    dump_head = repo_root / "logs" / "qwen_head_restore" / "dump"
    dump_mlp = repo_root / "logs" / "qwen_mlp" / "dump"

    if not (shard7_path.exists() and shard18_path.exists() and (armc_dir / "manifest.json").exists()):
        raise RuntimeError("Required local Qwen3.8 retained artifacts not present.")

    arm_c = _ReadOnlyArmCReader(armc_dir)

    # Load vendor shard 7 (L21-MLP, L22, L23) and shard 18 (mtp.layers.0):
    with safe_open(str(shard7_path), framework="pt", device="cpu") as f7:
        p21 = "model.language_model.layers.21"
        v21_mlp = {
            "ln_post": 1.0 + f7.get_tensor(f"{p21}.post_attention_layernorm.weight").to(torch.float32),
            "gate_proj": f7.get_tensor(f"{p21}.mlp.gate_proj.weight").to(torch.float32),
            "up_proj": f7.get_tensor(f"{p21}.mlp.up_proj.weight").to(torch.float32),
            "down_proj": f7.get_tensor(f"{p21}.mlp.down_proj.weight").to(torch.float32),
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

    with safe_open(str(shard18_path), framework="pt", device="cpu") as f18:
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

    # Load all 7 real non-symlink activation contexts (`454` tokens):
    ctx_names = ["corpus", "prefix0", "prefix1", "prefix2", "prefix3", "prefix4", "prefix5"]
    captures: dict[str, dict[str, torch.Tensor]] = {}
    for ctx in ctx_names:
        captures[ctx] = {
            "in22": torch.from_numpy(np.load(dump_layer / f"capture_{ctx}_in22.npy").astype(np.float32))[None, :, :],
            "cap_out22": torch.from_numpy(np.load(dump_layer / f"capture_{ctx}_out22.npy").astype(np.float32))[None, :, :],
            "vendor_orc22": torch.from_numpy(np.load(dump_layer / f"oracle_mlx_vendor_{ctx}_out22.npy").astype(np.float32))[None, :, :],
            "vendor_orc23": torch.from_numpy(np.load(dump_layer / f"oracle_mlx_vendor_{ctx}_out23.npy").astype(np.float32))[None, :, :],
            "armc_orc22": torch.from_numpy(np.load(dump_layer / f"oracle_mlx_armc_{ctx}_out22.npy").astype(np.float32))[None, :, :],
            "armc_orc23": torch.from_numpy(np.load(dump_layer / f"oracle_mlx_armc_{ctx}_out23.npy").astype(np.float32))[None, :, :],
        }

    # ==========================================================================
    # PART 1: Per-Context AND Per-Token Reconstructed-Forward Parity (454 tokens)
    # ==========================================================================
    armc_l22 = _load_gdn_layer_dict_armc(arm_c, 22)
    armc_l23 = _load_attn_layer_dict_armc(arm_c, 23)
    parity_rows: list[dict[str, Any]] = []
    max_vendor_ctx_l22 = 0.0
    max_vendor_tok_l22 = 0.0
    max_vendor_ctx_l23 = 0.0
    max_vendor_tok_l23 = 0.0
    max_armc_tok_l22 = 0.0
    max_armc_tok_l23 = 0.0

    with torch.no_grad():
        for ctx in ctx_names:
            cd = captures[ctx]
            yv22, _ = _forward_gdn_layer(cd["in22"], v22_meta, v22_meta["weights"], mode="full")
            yv23, _ = _forward_attn_layer(cd["cap_out22"], v23_meta, v23_meta["weights"], mode="full")
            yc22, _ = _forward_gdn_layer(cd["in22"], armc_l22, armc_l22["weights"], mode="full")
            yc23, _ = _forward_attn_layer(cd["armc_orc22"], armc_l23, armc_l23["weights"], mode="full")

            def _ctx_and_tok_rel(pred: torch.Tensor, ref: torch.Tensor) -> tuple[float, float, float]:
                diff = (pred - ref)[0]
                rf = ref[0]
                ctx_rel = float(diff.norm().item() / max(rf.norm().item(), 1e-12))
                tok_rels = (diff.norm(dim=-1) / torch.clamp(rf.norm(dim=-1), min=1e-12)).numpy()
                return ctx_rel, float(np.max(tok_rels)), float(np.percentile(tok_rels, 95))

            v22_c, v22_t, v22_p95 = _ctx_and_tok_rel(yv22, cd["vendor_orc22"])
            v23_c, v23_t, v23_p95 = _ctx_and_tok_rel(yv23, cd["vendor_orc23"])
            c22_c, c22_t, _ = _ctx_and_tok_rel(yc22, cd["armc_orc22"])
            c23_c, c23_t, _ = _ctx_and_tok_rel(yc23, cd["armc_orc23"])

            max_vendor_ctx_l22 = max(max_vendor_ctx_l22, v22_c)
            max_vendor_tok_l22 = max(max_vendor_tok_l22, v22_t)
            max_vendor_ctx_l23 = max(max_vendor_ctx_l23, v23_c)
            max_vendor_tok_l23 = max(max_vendor_tok_l23, v23_t)
            max_armc_tok_l22 = max(max_armc_tok_l22, c22_t)
            max_armc_tok_l23 = max(max_armc_tok_l23, c23_t)

            parity_rows.append(
                {
                    "context": ctx,
                    "tokens": int(cd["in22"].shape[1]),
                    "vendor_l22_context_rel_l2": v22_c,
                    "vendor_l22_max_per_token_rel_l2": v22_t,
                    "vendor_l22_p95_per_token_rel_l2": v22_p95,
                    "vendor_l23_context_rel_l2": v23_c,
                    "vendor_l23_max_per_token_rel_l2": v23_t,
                    "vendor_l23_p95_per_token_rel_l2": v23_p95,
                    "armc_l22_max_per_token_rel_l2": c22_t,
                    "armc_l23_max_per_token_rel_l2": c23_t,
                }
            )

    # ==========================================================================
    # PART 2: All-64-Layer (`496` Tower Projections) Tier-0 Weight-Norm KL Census
    # ==========================================================================
    t0_cen = time.perf_counter()
    gdn_attn_kls: list[float] = []
    full_attn_kls: list[float] = []
    swiglu_kls: list[float] = []
    depth_band_rows: list[dict[str, Any]] = []
    total_projections_censused = 0
    per_layer_compact: list[dict[str, Any]] = []

    for lyr in range(64):
        is_attn = lyr in FULL_ATTN_LAYERS
        pfx = f"model.language_model.layers.{lyr}"
        if is_attn:
            attn_keys = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj"]
        else:
            attn_keys = [
                "linear_attn.in_proj_qkv",
                "linear_attn.in_proj_z",
                "linear_attn.in_proj_a",
                "linear_attn.in_proj_b",
                "linear_attn.out_proj",
            ]
        mlp_keys = ["mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]
        w_tmp = {k: torch.from_numpy(arm_c.read_fp32(f"{pfx}.{k}.weight")) for k in (attn_keys + mlp_keys)}
        total_projections_censused += len(w_tmp)

        # Tier-0 weight-block energy KL on operator block (GDN vs Full-Attn) and on SwiGLU block:
        sl_op = _build_semantic_slices_generic(w_tmp, attn_keys, is_gdn=not is_attn)
        s2_op = np.array(
            [float(w_tmp[k][idx].reshape(-1, 128).abs().amax(dim=1).pow(2).mean().item()) for (k, _, idx) in sl_op],
            dtype=np.float64,
        )
        cnt_op = np.array([int(idx.numel()) * int(w_tmp[k].shape[1]) for (k, _, idx) in sl_op], dtype=np.int64)
        kl_op = compute_sensitivity_kl_diagnostics(s2_op, cnt_op)["kl_w_to_q_nats"]

        sl_mlp = _build_semantic_slices_generic(w_tmp, mlp_keys, is_gdn=not is_attn)
        s2_mlp = np.array(
            [float(w_tmp[k][idx].reshape(-1, 128).abs().amax(dim=1).pow(2).mean().item()) for (k, _, idx) in sl_mlp],
            dtype=np.float64,
        )
        cnt_mlp = np.array([int(idx.numel()) * int(w_tmp[k].shape[1]) for (k, _, idx) in sl_mlp], dtype=np.int64)
        kl_mlp = compute_sensitivity_kl_diagnostics(s2_mlp, cnt_mlp)["kl_w_to_q_nats"]

        if is_attn:
            full_attn_kls.append(kl_op)
        else:
            gdn_attn_kls.append(kl_op)
        swiglu_kls.append(kl_mlp)
        per_layer_compact.append(
            {
                "layer": lyr,
                "operator_type": "full_attn" if is_attn else "gated_deltanet",
                "tier0_operator_weight_kl_nats": round(kl_op, 6),
                "tier0_operator_gini": round(_gini_coeff(s2_op), 6),
                "tier0_swiglu_weight_kl_nats": round(kl_mlp, 6),
            }
        )
        del w_tmp

    for b_name, lo, hi in (("early_L00_L15", 0, 16), ("middle_L16_L47", 16, 48), ("late_L48_L63", 48, 64)):
        sub = [r for r in per_layer_compact if lo <= r["layer"] < hi]
        fa_sub = [r["tier0_operator_weight_kl_nats"] for r in sub if r["operator_type"] == "full_attn"]
        gd_sub = [r["tier0_operator_weight_kl_nats"] for r in sub if r["operator_type"] == "gated_deltanet"]
        ml_sub = [r["tier0_swiglu_weight_kl_nats"] for r in sub]
        depth_band_rows.append(
            {
                "depth_band": b_name,
                "mean_full_attn_tier0_kl_nats": round(float(np.mean(fa_sub)), 6),
                "mean_gdn_tier0_kl_nats": round(float(np.mean(gd_sub)), 6),
                "mean_swiglu_tier0_kl_nats": round(float(np.mean(ml_sub)), 6),
            }
        )
    census_wall_s = time.perf_counter() - t0_cen

    # ==========================================================================
    # PART 3: Multi-Layer Causal Activation Propagation (`L24..L31` + `mtp.0`),
    #         3-Tier Diagnostic Cascade, Calibration Sweep, Math-vs-Chat MLP,
    #         & Cold `WRPR\x01` Task-Weighted Residual Repair on `L23 v_proj`
    # ==========================================================================
    armc_chain: dict[int, dict[str, Any]] = {}
    for lyr in range(24, 32):
        armc_chain[lyr] = (
            _load_attn_layer_dict_armc(arm_c, lyr)
            if lyr in FULL_ATTN_LAYERS
            else _load_gdn_layer_dict_armc(arm_c, lyr)
        )

    # Propagate all 7 contexts causally from `armc_orc23` through L24..L31:
    layer_inputs_armc: dict[int, dict[str, torch.Tensor]] = {24: {}}
    with torch.no_grad():
        for ctx in ctx_names:
            layer_inputs_armc[24][ctx] = captures[ctx]["armc_orc23"]
        for lyr in range(24, 31):
            layer_inputs_armc[lyr + 1] = {}
            md = armc_chain[lyr]
            fn = _forward_attn_layer if md["kind"] == "attn" else _forward_gdn_layer
            for ctx in ctx_names:
                y_next, _ = fn(layer_inputs_armc[lyr][ctx], md, md["weights"], mode="full")
                layer_inputs_armc[lyr + 1][ctx] = y_next

    # Load post-L63 hidden states for `mtp.layers.0` (`prefix_hidden_fp32.npy` [98, 5120] & `corpus_hidden_fp32.npy` [356, 5120]):
    pref_h63 = torch.from_numpy(np.load(dump_head / "prefix_hidden_fp32.npy").astype(np.float32))
    corp_h63 = torch.from_numpy(np.load(dump_head / "corpus_hidden_fp32.npy").astype(np.float32))
    # Split 98 prefix tokens into 52 cal + 46 eval matching prefix0..2 (52) and prefix3..5 (46)!
    mtp_inputs = {
        "cal52": [pref_h63[:52][None, :, :]],
        "ev46": [pref_h63[52:][None, :, :]],
        "corp356": [corp_h63[None, :, :]],
    }

    cal_ctxs = ["prefix0", "prefix1", "prefix2"]
    eval46_ctxs = ["prefix3", "prefix4", "prefix5"]

    vjp_boundaries_probed = 0
    vjp_boundaries_skipped_by_tier01 = 0

    def _eval_multilayer_boundary(
        b_name: str,
        meta: dict[str, Any],
        active_keys: list[str],
        fwd_mode: str,
        cal_xs: list[torch.Tensor],
        ev46_xs: list[torch.Tensor],
        corp_xs: list[torch.Tensor],
    ) -> dict[str, Any]:
        nonlocal vjp_boundaries_probed, vjp_boundaries_skipped_by_tier01
        is_gdn = meta["kind"] == "gdn"
        fwd_fn = _forward_gdn_layer if is_gdn else _forward_attn_layer
        base_w = meta["weights"]
        slices = _build_semantic_slices_generic(base_w, active_keys, is_gdn=is_gdn)
        n_grp = len(slices)
        grp_counts = np.array([int(idx.numel()) * int(base_w[k].shape[1]) for (k, _, idx) in slices], dtype=np.int64)
        tot_w = int(np.sum(grp_counts))
        header_bits = float((16 + n_grp) * 8)
        n_cal_tok = sum(int(x.shape[1]) for x in cal_xs)

        # Tier-0: Zero-forward weight block-amax^2 KL:
        s2_t0 = np.array(
            [float(base_w[k][idx].reshape(-1, 128).abs().amax(dim=1).pow(2).mean().item()) for (k, _, idx) in slices],
            dtype=np.float64,
        )
        diag_t0 = compute_sensitivity_kl_diagnostics(s2_t0, grp_counts, metadata_bits_total=header_bits)

        # Tier-1: 1-forward activation-column energy + structural gate check (`q_gate` / `v_proj` heterogeneity):
        with torch.no_grad():
            ref46 = torch.cat([fwd_fn(x, meta, base_w, mode=fwd_mode)[0].reshape(-1, 5120) for x in ev46_xs], dim=0)
            ref_corp = fwd_fn(corp_xs[0], meta, base_w, mode=fwd_mode)[0].reshape(-1, 5120)
            in_col_sq: dict[str, torch.Tensor] = {}
            for xc in cal_xs:
                _, aux = fwd_fn(xc, meta, base_w, mode="full")
                if is_gdn:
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

        # 3-Tier Cascade Gate:
        # Run Tier-2 (4 backward VJP probes) ONLY when Tier-0 Weight-KL >= 0.02 nats OR the boundary
        # contains multi-role Full-Attention projections (`self_attn.v_proj` + `self_attn.q_proj`),
        # automatically skipping near-isotropic GDN (`Tier-0 <= 0.002`) and SwiGLU (`Tier-0 <= 0.002`) at ZERO backward cost!
        has_full_attn_roles = ("self_attn.v_proj" in active_keys) and ("self_attn.q_proj" in active_keys)
        tier2_triggered = bool(has_full_attn_roles or diag_t0["kl_w_to_q_nats"] >= 0.02)

        t_vjp0 = time.perf_counter()
        if tier2_triggered:
            vjp_boundaries_probed += 1
            gen_h = torch.Generator().manual_seed(20261212 + len(b_name))
            pm_req = {k: (base_w[k].clone().requires_grad_(True) if k in active_keys else base_w[k]) for k in base_w}
            vjp_sens_per_w = np.zeros(n_grp, dtype=np.float64)
            for _ in range(4):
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
                    vjp_sens_per_w[g_i] += (
                        float((g_sl.to(torch.float64).pow(2).sum(dim=1) * amax2).sum().item())
                        / (4.0 * float(n_cal_tok) * float(grp_counts[g_i]))
                    )
            diag_t2 = compute_sensitivity_kl_diagnostics(vjp_sens_per_w, grp_counts, metadata_bits_total=header_bits)
            dp_res = solve_exact_discrete_bit_allocation_dp(
                vjp_sens_per_w, grp_counts, mean_bits_target=4.0, metadata_bits_total=header_bits, b_min=2, b_max=8
            )
            unif_mod = float(np.sum(grp_counts * vjp_sens_per_w * (2.0 ** -8.0)))
            dp_l2_gain = math.sqrt(unif_mod / max(dp_res["modeled_mse"], 1e-30))
            route_active = bool(dp_l2_gain >= 1.05 and any(b != 4 for b in dp_res["bits"]))
            b_sel = np.array(dp_res["bits"], dtype=np.int64) if route_active else np.full(n_grp, 4, dtype=np.int64)
        else:
            vjp_boundaries_skipped_by_tier01 += 1
            diag_t2 = diag_t1
            dp_l2_gain = 1.0
            route_active = False
            b_sel = np.full(n_grp, 4, dtype=np.int64)
        vjp_cal_ms = (time.perf_counter() - t_vjp0) * 1000.0

        # Evaluate Uniform 4-bit vs Cascade-Routed KL-DP under matched total byte ceiling:
        def _eval_bits(b_vec: np.ndarray, charge_hdr: bool) -> tuple[int, float, float]:
            pm_q = {k: w.clone() for k, w in base_w.items()}
            n_bytes = (16 + n_grp) if charge_hdr else 16
            for g_i, (k, _, r_idx) in enumerate(slices):
                dq, sb = _block128_quantize_dequantize_fp32_clean(base_w[k][r_idx], int(b_vec[g_i]))
                pm_q[k][r_idx] = dq
                n_bytes += sb
            with torch.no_grad():
                q46 = torch.cat([fwd_fn(x, meta, pm_q, mode=fwd_mode)[0].reshape(-1, 5120) for x in ev46_xs], dim=0)
                qc = fwd_fn(corp_xs[0], meta, pm_q, mode=fwd_mode)[0].reshape(-1, 5120)
                e46 = float((q46 - ref46).norm().item() / max(ref46.norm().item(), 1e-12))
                ec = float((qc - ref_corp).norm().item() / max(ref_corp.norm().item(), 1e-12))
            return n_bytes, e46, ec

        bytes_u, err46_u, errc_u = _eval_bits(np.full(n_grp, 4, dtype=np.int64), charge_hdr=False)
        if route_active:
            bytes_r, err46_r, errc_r = _eval_bits(b_sel, charge_hdr=True)
        else:
            bytes_r, err46_r, errc_r = bytes_u, err46_u, errc_u

        return {
            "boundary": b_name,
            "weights_count": tot_w,
            "groups_512": n_grp,
            "tier0_weight_kl_nats": round(diag_t0["kl_w_to_q_nats"], 6),
            "tier1_act_kl_nats": round(diag_t1["kl_w_to_q_nats"], 6),
            "tier2_vjp_probed": tier2_triggered,
            "tier2_vjp_kl_nats": round(diag_t2["kl_w_to_q_nats"], 6) if tier2_triggered else None,
            "tier2_calibration_wall_ms": round(vjp_cal_ms, 2),
            "dp_predicted_l2_gain": round(dp_l2_gain, 4),
            "cascade_decision": "ROUTE_KL_DP" if route_active else "ABSTAIN_UNIFORM_4B",
            "uniform_bytes": bytes_u,
            "routed_bytes": bytes_r,
            "budget_respected": bool(bytes_r <= bytes_u),
            "uniform_46tok_rel_l2": round(err46_u, 6),
            "routed_46tok_rel_l2": round(err46_r, 6),
            "gain_46tok_x": round(err46_u / max(err46_r, 1e-12), 4),
            "uniform_corpus356_rel_l2": round(errc_u, 6),
            "routed_corpus356_rel_l2": round(errc_r, 6),
            "gain_corpus356_x": round(errc_u / max(errc_r, 1e-12), 4),
        }

    def _tower_io(lyr_in_map: dict[str, torch.Tensor]) -> tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]:
        return (
            [lyr_in_map[c] for c in cal_ctxs],
            [lyr_in_map[c] for c in eval46_ctxs],
            [lyr_in_map["corpus"]],
        )

    multilayer_rows = [
        _eval_multilayer_boundary(
            "M01_Vendor_L22_GDN_5Proj",
            v22_meta,
            [k for k in v22_meta["weights"] if k.startswith("linear_attn.")],
            "gdn_only",
            *_tower_io({c: captures[c]["in22"] for c in ctx_names}),
        ),
        _eval_multilayer_boundary(
            "M02_Vendor_L22_SwiGLU_3Proj",
            v22_meta,
            [k for k in v22_meta["weights"] if k.startswith("mlp.")],
            "swiglu_only",
            *_tower_io({c: captures[c]["in22"] for c in ctx_names}),
        ),
        _eval_multilayer_boundary(
            "M03_Vendor_L23_Attn_4Proj",
            v23_meta,
            [k for k in v23_meta["weights"] if k.startswith("self_attn.")],
            "attn_only",
            *_tower_io({c: captures[c]["cap_out22"] for c in ctx_names}),
        ),
        _eval_multilayer_boundary(
            "M04_Vendor_L23_Complete_7Proj",
            v23_meta,
            list(v23_meta["weights"].keys()),
            "full",
            *_tower_io({c: captures[c]["cap_out22"] for c in ctx_names}),
        ),
        _eval_multilayer_boundary(
            "M05_ArmC_L24_GDN_5Proj",
            armc_chain[24],
            [k for k in armc_chain[24]["weights"] if k.startswith("linear_attn.")],
            "gdn_only",
            *_tower_io(layer_inputs_armc[24]),
        ),
        _eval_multilayer_boundary(
            "M06_ArmC_L25_SwiGLU_3Proj",
            armc_chain[25],
            [k for k in armc_chain[25]["weights"] if k.startswith("mlp.")],
            "swiglu_only",
            *_tower_io(layer_inputs_armc[25]),
        ),
        _eval_multilayer_boundary(
            "M07_ArmC_L27_Attn_4Proj",
            armc_chain[27],
            [k for k in armc_chain[27]["weights"] if k.startswith("self_attn.")],
            "attn_only",
            *_tower_io(layer_inputs_armc[27]),
        ),
        _eval_multilayer_boundary(
            "M08_ArmC_L31_Attn_4Proj",
            armc_chain[31],
            [k for k in armc_chain[31]["weights"] if k.startswith("self_attn.")],
            "attn_only",
            *_tower_io(layer_inputs_armc[31]),
        ),
        _eval_multilayer_boundary(
            "M09_Vendor_MTP0_Attn_4Proj",
            vmtp_meta,
            [k for k in vmtp_meta["weights"] if k.startswith("self_attn.")],
            "attn_only",
            mtp_inputs["cal52"],
            mtp_inputs["ev46"],
            mtp_inputs["corp356"],
        ),
        _eval_multilayer_boundary(
            "M10_Vendor_MTP0_Complete_7Proj",
            vmtp_meta,
            list(vmtp_meta["weights"].keys()),
            "full",
            mtp_inputs["cal52"],
            mtp_inputs["ev46"],
            mtp_inputs["corp356"],
        ),
    ]

    # Calibration token-count sweep (14 vs 52 vs 98 tokens evaluated on disjoint 356-token corpus) on Vendor L23 Attn:
    cal_sweep_rows: list[dict[str, Any]] = []
    attn_keys_23 = [k for k in v23_meta["weights"] if k.startswith("self_attn.")]
    for cal_label, c_list in (
        ("14tok_prefix0", ["prefix0"]),
        ("52tok_prefix012", ["prefix0", "prefix1", "prefix2"]),
        ("98tok_prefix012345", ["prefix0", "prefix1", "prefix2", "prefix3", "prefix4", "prefix5"]),
    ):
        r_sw = _eval_multilayer_boundary(
            f"CalSweep_{cal_label}",
            v23_meta,
            attn_keys_23,
            "attn_only",
            [captures[c]["cap_out22"] for c in c_list],
            [captures[c]["cap_out22"] for c in eval46_ctxs],
            [captures["corpus"]["cap_out22"]],
        )
        cal_sweep_rows.append(
            {
                "calibration_set": cal_label,
                "tier2_vjp_kl_nats": r_sw["tier2_vjp_kl_nats"],
                "corpus356_routed_rel_l2": r_sw["routed_corpus356_rel_l2"],
                "corpus356_gain_x": r_sw["gain_corpus356_x"],
            }
        )

    # Math/Code/Reasoning vs Chat/Knowledge MLP Activation Sensitivity (`logs/qwen_mlp/dump/`):
    math_files = sorted(dump_mlp.glob("x_*_math-*.npy")) + sorted(dump_mlp.glob("x_*_reason-*.npy"))
    chat_files = sorted(dump_mlp.glob("x_*_chat-*.npy")) + sorted(dump_mlp.glob("x_*_know-*.npy"))
    x_math = torch.from_numpy(np.concatenate([np.load(p).astype(np.float32).reshape(-1, 5120) for p in math_files[:8]], axis=0))
    x_chat = torch.from_numpy(np.concatenate([np.load(p).astype(np.float32).reshape(-1, 5120) for p in chat_files[:8]], axis=0))
    # Compare activation-column KL divergence on L21, L22, L23 SwiGLU under Math/Reason vs Chat/Know:
    col_e_math = (x_math**2).mean(dim=0).numpy().astype(np.float64)
    col_e_chat = (x_chat**2).mean(dim=0).numpy().astype(np.float64)
    p_math = col_e_math / np.sum(col_e_math)
    p_chat = col_e_chat / np.sum(col_e_chat)
    kl_math_vs_chat_cols = float(np.sum(p_math * np.log(np.maximum(p_math, 1e-30) / np.maximum(p_chat, 1e-30))))

    # Cold `WRPR\x01` Task-Weighted Residual Repair on Real Vendor L23 `v_proj` (`[1024, 5120]`)
    # inside Complete L23 Attention Forward (`4-bit base + rank-32 INT8 activation-weighted WRPR` vs Uniform 4-bit & Uniform 5-bit):
    wv23_np = v23_meta["weights"]["self_attn.v_proj"].numpy().astype(np.float64)
    with torch.no_grad():
        u_cal_l23 = torch.cat(
            [_rms_norm_pt(captures[c]["cap_out22"], v23_meta["ln_in"]).reshape(-1, 5120) for c in cal_ctxs], dim=0
        ).numpy().astype(np.float64)
    # Empirical output-row VJP root-sensitivity G_v^{1/2} [1024, 1024] + input root-covariance C_x^{1/2} [5120, 5120]:
    gen_vr = torch.Generator().manual_seed(20261223)
    wv_req = v23_meta["weights"]["self_attn.v_proj"].clone().requires_grad_(True)
    pm_vreq = dict(v23_meta["weights"])
    pm_vreq["self_attn.v_proj"] = wv_req
    row_g_acc = np.zeros(1024, dtype=np.float64)
    for _ in range(4):
        if wv_req.grad is not None:
            wv_req.grad.zero_()
        lv = torch.tensor(0.0, dtype=torch.float32)
        for c in cal_ctxs:
            yv, _ = _forward_attn_layer(captures[c]["cap_out22"], v23_meta, pm_vreq, mode="attn_only")
            rad = torch.randint(0, 2, yv.shape, generator=gen_vr, dtype=torch.float32) * 2.0 - 1.0
            lv = lv + (yv * rad).sum()
        lv.backward()
        assert wv_req.grad is not None
        row_g_acc += wv_req.grad.to(torch.float64).pow(2).mean(dim=1).numpy() / 4.0
    row_g_sqrt_v = np.sqrt(row_g_acc + 0.05 * float(np.mean(row_g_acc)))
    gv_sqrt = np.diag(row_g_sqrt_v)
    gv_inv_sqrt = np.diag(1.0 / row_g_sqrt_v)

    cx_mat = (u_cal_l23.T @ u_cal_l23) / float(u_cal_l23.shape[0])
    lam_d = 0.05 * float(np.trace(cx_mat) / 5120.0)
    eig_vals, eig_vecs = np.linalg.eigh(cx_mat)
    eig_damped = np.sqrt(np.maximum(eig_vals, 0.0) + lam_d)
    cx_sqrt = (eig_vecs * eig_damped[None, :]) @ eig_vecs.T
    cx_inv_sqrt = (eig_vecs * (1.0 / eig_damped)[None, :]) @ eig_vecs.T

    blob_v4_plain = pack_wrpr_container(wv23_np, base_bits=4, repair_kind="none", block_size=128)
    blob_v4_task32 = pack_wrpr_container(
        wv23_np,
        base_bits=4,
        repair_kind="task_lowrank",
        rank_r=32,
        g_sqrt=gv_sqrt,
        g_pinv_sqrt=gv_inv_sqrt,
        cx_sqrt=cx_sqrt,
        cx_pinv_sqrt=cx_inv_sqrt,
        block_size=128,
    )
    blob_v5_plain = pack_wrpr_container(wv23_np, base_bits=5, repair_kind="none", block_size=128)

    wv_4b, _, _ = cold_unpack_wrpr_container(blob_v4_plain)
    wv_4b_rep32, _, _ = cold_unpack_wrpr_container(blob_v4_task32)
    wv_5b, _, _ = cold_unpack_wrpr_container(blob_v5_plain)

    with torch.no_grad():
        xc_corp = captures["corpus"]["cap_out22"]
        ref_a23, _ = _forward_attn_layer(xc_corp, v23_meta, v23_meta["weights"], mode="attn_only")

        def _vproj_only_err(wv_cand: np.ndarray) -> float:
            pm_c = dict(v23_meta["weights"])
            pm_c["self_attn.v_proj"] = torch.from_numpy(wv_cand.astype(np.float32))
            yc, _ = _forward_attn_layer(xc_corp, v23_meta, pm_c, mode="attn_only")
            return float((yc - ref_a23).norm().item() / max(ref_a23.norm().item(), 1e-12))

        vproj_err_4b = _vproj_only_err(wv_4b)
        vproj_err_rep32 = _vproj_only_err(wv_4b_rep32)
        vproj_err_5b = _vproj_only_err(wv_5b)

    # ==========================================================================
    # PART 4: Converged Block Subspace SVD, 6-Layer Subspace Transport
    #         (`L22 -> L23 -> L24 -> L25 -> L26 -> L27`), & Recursive Pullback
    # ==========================================================================
    # 4A. Small-matrix exact dense SVD control (`128 x 128` with closely spaced singular values `[5.0, 4.15, 4.11, 2.55, 2.31, 2.28]`):
    rng_ctrl = np.random.default_rng(20261218)
    u_ct, _ = np.linalg.qr(rng_ctrl.standard_normal((128, 128)))
    v_ct, _ = np.linalg.qr(rng_ctrl.standard_normal((128, 128)))
    s_ct = np.concatenate([np.array([5.0, 4.15, 4.11, 2.55, 2.31, 2.28]), np.linspace(1.8, 0.05, 122)])
    m_ct = (u_ct * s_ct[None, :]) @ v_ct.T
    ctrl_svd = converged_block_subspace_svd(
        lambda v: m_ct @ v, lambda u: m_ct.T @ u, dim=128, k_top=6, block_b=12, n_iters=18, seed=11
    )
    dense_ctrl_max_sv_err = float(np.max(np.abs(np.array(ctrl_svd["singular_values"]) - s_ct[:6])))

    # 4B. Build exact FP64 per-layer token-13 JVP/VJP operators across the 6-layer causal chain `L22..L27`:
    chain_metas: list[tuple[str, dict[str, Any]]] = [
        ("L22_Vendor_GDN", v22_meta),
        ("L23_Vendor_FullAttn", v23_meta),
        ("L24_ArmC_GDN", armc_chain[24]),
        ("L25_ArmC_GDN", armc_chain[25]),
        ("L26_ArmC_GDN", armc_chain[26]),
        ("L27_ArmC_FullAttn", armc_chain[27]),
    ]
    x_chain_64: list[torch.Tensor] = [captures["prefix0"]["in22"].to(torch.float64)]
    w_chain_64: list[dict[str, torch.Tensor]] = []
    for _, md in chain_metas:
        w64 = {k: v.to(torch.float64) for k, v in md["weights"].items()}
        w_chain_64.append(w64)
        fn = _forward_gdn_layer if md["kind"] == "gdn" else _forward_attn_layer
        with torch.no_grad():
            yn, _ = fn(x_chain_64[-1], md, w64, mode="full")
            x_chain_64.append(yn)

    t_tok = int(x_chain_64[0].shape[1]) - 1  # token 13
    z0_tok = torch.zeros(5120, dtype=torch.float64)

    def _make_layer_jvp_vjp(idx_c: int) -> tuple[Any, Any, Any, Any]:
        _, md = chain_metas[idx_c]
        w64 = w_chain_64[idx_c]
        xb = x_chain_64[idx_c]
        fn = _forward_gdn_layer if md["kind"] == "gdn" else _forward_attn_layer

        def _f_tok(delta: torch.Tensor) -> torch.Tensor:
            xm = xb.clone()
            xm[0, t_tok, :] = xb[0, t_tok, :] + delta
            return fn(xm, md, w64, mode="full")[0][0, t_tok, :]

        def _f_batch(delta_b: torch.Tensor) -> torch.Tensor:
            bsz = int(delta_b.shape[0])
            xm = xb.expand(bsz, -1, -1).clone()
            xm[:, t_tok, :] = xm[:, t_tok, :] + delta_b
            return fn(xm, md, w64, mode="full")[0][:, t_tok, :]

        def _jvp(v_np: np.ndarray) -> np.ndarray:
            _, jv = torch.autograd.functional.jvp(_f_tok, (z0_tok,), (torch.from_numpy(v_np),))
            return jv.detach().numpy()

        def _vjp(u_np: np.ndarray) -> np.ndarray:
            _, jtu = torch.autograd.functional.vjp(_f_tok, (z0_tok,), (torch.from_numpy(u_np),))
            return jtu[0].detach().numpy()

        def _bjvp(v_mat_np: np.ndarray) -> np.ndarray:
            bsz = int(v_mat_np.shape[1])
            z0_b = torch.zeros((bsz, 5120), dtype=torch.float64)
            _, jv = torch.autograd.functional.jvp(_f_batch, (z0_b,), (torch.from_numpy(v_mat_np.T.copy()),))
            return jv.detach().numpy().T

        def _bvjp(u_mat_np: np.ndarray) -> np.ndarray:
            bsz = int(u_mat_np.shape[1])
            z0_b = torch.zeros((bsz, 5120), dtype=torch.float64)
            _, jtu = torch.autograd.functional.vjp(_f_batch, (z0_b,), (torch.from_numpy(u_mat_np.T.copy()),))
            return jtu[0].detach().numpy().T

        return _jvp, _vjp, _bjvp, _bvjp

    # Multi-seed & iteration convergence audit on L22 and L23 (reconciling Phase K's 10-iter non-descending deflation!):
    jvp22, vjp22, bjvp22, bvjp22 = _make_layer_jvp_vjp(0)
    jvp23, vjp23, bjvp23, bvjp23 = _make_layer_jvp_vjp(1)
    l22_seed_a = converged_block_subspace_svd(
        jvp22, vjp22, 5120, k_top=6, block_b=14, n_iters=20, seed=101, batch_jvp_fn=bjvp22, batch_vjp_fn=bvjp22
    )
    l22_seed_b = converged_block_subspace_svd(
        jvp22, vjp22, 5120, k_top=6, block_b=14, n_iters=20, seed=202, batch_jvp_fn=bjvp22, batch_vjp_fn=bvjp22
    )
    l22_iter8 = converged_block_subspace_svd(
        jvp22, vjp22, 5120, k_top=6, block_b=14, n_iters=8, seed=101, batch_jvp_fn=bjvp22, batch_vjp_fn=bvjp22
    )
    l22_seed_spread = float(np.max(np.abs(np.array(l22_seed_a["singular_values"][:3]) - np.array(l22_seed_b["singular_values"][:3]))))

    chain_svd_results: list[dict[str, Any]] = []
    u_list: list[np.ndarray] = []
    v_list: list[np.ndarray] = []
    prod_sigma1 = 1.0
    for idx_c, (c_label, _) in enumerate(chain_metas):
        if idx_c == 0:
            res_c = l22_seed_a
        elif idx_c == 1:
            res_c = converged_block_subspace_svd(
                jvp23, vjp23, 5120, k_top=6, block_b=14, n_iters=18, seed=102, batch_jvp_fn=bjvp23, batch_vjp_fn=bvjp23
            )
        else:
            j_f, vj_f, bj_f, bvj_f = _make_layer_jvp_vjp(idx_c)
            res_c = converged_block_subspace_svd(
                j_f, vj_f, 5120, k_top=6, block_b=14, n_iters=18, seed=101 + idx_c, batch_jvp_fn=bj_f, batch_vjp_fn=bvj_f
            )
        prod_sigma1 *= res_c["singular_values"][0]
        u_list.append(res_c["U"])
        v_list.append(res_c["V"])
        chain_svd_results.append(
            {
                "layer": c_label,
                "top6_singular_values": [round(x, 6) for x in res_c["singular_values"]],
                "strictly_descending": res_c["strictly_descending"],
                "max_rel_forward_residual": res_c["max_rel_forward_residual"],
                "max_rel_adjoint_residual": res_c["max_rel_adjoint_residual"],
                "left_orth_frob_err": res_c["left_orthonormality_frob_err"],
                "right_orth_frob_err": res_c["right_orthonormality_frob_err"],
            }
        )

    # Principal angles cos(theta_k) = svd(U_l^T V_{l+1}) across all 5 adjacent transitions L22->L23..L26->L27:
    principal_angle_rows: list[dict[str, Any]] = []
    for idx_c in range(len(chain_metas) - 1):
        ov = u_list[idx_c].T @ v_list[idx_c + 1]  # [6, 6]
        cos_angles = np.clip(np.linalg.svd(ov, compute_uv=False), 0.0, 1.0)
        deg_angles = np.degrees(np.arccos(cos_angles))
        principal_angle_rows.append(
            {
                "transition": f"{chain_metas[idx_c][0]} -> {chain_metas[idx_c + 1][0]}",
                "cos_principal_angles_top6": [round(float(c), 6) for c in cos_angles],
                "principal_angles_deg_top6": [round(float(d), 2) for d in deg_angles],
                "subspace_overlap_frob_sq_over_6": round(float(np.sum(cos_angles**2) / 6.0), 6),
            }
        )

    # End-to-end 6-layer composed Jacobian `J_{22->27}` top-3 singular values vs naive product `prod sigma_1(J_l)`:
    def _f_chain6_tok(delta: torch.Tensor) -> torch.Tensor:
        cur = x_chain_64[0].clone()
        cur[0, t_tok, :] = x_chain_64[0][0, t_tok, :] + delta
        for idx_c, (_, md) in enumerate(chain_metas):
            fn = _forward_gdn_layer if md["kind"] == "gdn" else _forward_attn_layer
            cur, _ = fn(cur, md, w_chain_64[idx_c], mode="full")
        return cur[0, t_tok, :]

    def _f_chain6_batch(delta_b: torch.Tensor) -> torch.Tensor:
        bsz = int(delta_b.shape[0])
        cur = x_chain_64[0].expand(bsz, -1, -1).clone()
        cur[:, t_tok, :] = cur[:, t_tok, :] + delta_b
        for idx_c, (_, md) in enumerate(chain_metas):
            fn = _forward_gdn_layer if md["kind"] == "gdn" else _forward_attn_layer
            cur, _ = fn(cur, md, w_chain_64[idx_c], mode="full")
        return cur[:, t_tok, :]

    def _bjvp_chain6(v_mat_np: np.ndarray) -> np.ndarray:
        bsz = int(v_mat_np.shape[1])
        z0_b = torch.zeros((bsz, 5120), dtype=torch.float64)
        _, jv = torch.autograd.functional.jvp(_f_chain6_batch, (z0_b,), (torch.from_numpy(v_mat_np.T.copy()),))
        return jv.detach().numpy().T

    def _bvjp_chain6(u_mat_np: np.ndarray) -> np.ndarray:
        bsz = int(u_mat_np.shape[1])
        z0_b = torch.zeros((bsz, 5120), dtype=torch.float64)
        _, jtu = torch.autograd.functional.vjp(_f_chain6_batch, (z0_b,), (torch.from_numpy(u_mat_np.T.copy()),))
        return jtu[0].detach().numpy().T

    chain6_svd = converged_block_subspace_svd(
        lambda v: torch.autograd.functional.jvp(_f_chain6_tok, (z0_tok,), (torch.from_numpy(v),))[1].detach().numpy(),
        lambda u: torch.autograd.functional.vjp(_f_chain6_tok, (z0_tok,), (torch.from_numpy(u),))[1][0].detach().numpy(),
        dim=5120,
        k_top=3,
        block_b=8,
        n_iters=12,
        seed=62227,
        batch_jvp_fn=_bjvp_chain6,
        batch_vjp_fn=_bvjp_chain6,
    )

    # 4C. Recursive Downstream Pullback Test (`G_{22->23} = J_{22}^T (J_{23}^T J_{23}) J_{22}` vs Local `G_{22}`):
    # Compare allocating bits across L22's 8 projections using Local L22 output VJP vs Downstream L23-output VJP
    # at aggressive 3.0-bit mean budget where sensitivity ranking matters strongly, measured at L23's output!
    sl_22_all = _build_semantic_slices_generic(v22_meta["weights"], list(v22_meta["weights"].keys()), is_gdn=True)
    cnt_22 = np.array(
        [int(idx.numel()) * int(v22_meta["weights"][k].shape[1]) for (k, _, idx) in sl_22_all], dtype=np.int64
    )
    gen_pb = torch.Generator().manual_seed(20261219)
    pm22_loc = {k: v.clone().requires_grad_(True) for k, v in v22_meta["weights"].items()}
    pm22_ds = {k: v.clone().requires_grad_(True) for k, v in v22_meta["weights"].items()}
    sens_loc = np.zeros(len(sl_22_all), dtype=np.float64)
    sens_ds = np.zeros(len(sl_22_all), dtype=np.float64)
    for _ in range(4):
        for k in pm22_loc:
            if pm22_loc[k].grad is not None:
                pm22_loc[k].grad.zero_()
            if pm22_ds[k].grad is not None:
                pm22_ds[k].grad.zero_()
        l_loc = torch.tensor(0.0, dtype=torch.float32)
        l_ds = torch.tensor(0.0, dtype=torch.float32)
        for c in cal_ctxs:
            xc = captures[c]["in22"]
            y22_l, _ = _forward_gdn_layer(xc, v22_meta, pm22_loc, mode="full")
            rad = torch.randint(0, 2, y22_l.shape, generator=gen_pb, dtype=torch.float32) * 2.0 - 1.0
            l_loc = l_loc + (y22_l * rad).sum()

            y22_d, _ = _forward_gdn_layer(xc, v22_meta, pm22_ds, mode="full")
            y23_d, _ = _forward_attn_layer(y22_d, v23_meta, v23_meta["weights"], mode="full")
            l_ds = l_ds + (y23_d * rad).sum()
        l_loc.backward()
        l_ds.backward()
        for g_i, (k, _, r_idx) in enumerate(sl_22_all):
            amax2 = (v22_meta["weights"][k][r_idx].reshape(-1, 128).abs().amax(dim=1) ** 2).to(torch.float64)
            gl = pm22_loc[k].grad[r_idx].reshape(-1, 128).to(torch.float64)
            gd = pm22_ds[k].grad[r_idx].reshape(-1, 128).to(torch.float64)
            sens_loc[g_i] += float((gl.pow(2).sum(dim=1) * amax2).sum().item()) / float(cnt_22[g_i])
            sens_ds[g_i] += float((gd.pow(2).sum(dim=1) * amax2).sum().item()) / float(cnt_22[g_i])

    hdr22 = float((16 + len(sl_22_all)) * 8)
    dp_loc3 = solve_exact_discrete_bit_allocation_dp(sens_loc, cnt_22, 3.0, hdr22, b_min=2, b_max=6)
    dp_ds3 = solve_exact_discrete_bit_allocation_dp(sens_ds, cnt_22, 3.0, hdr22, b_min=2, b_max=6)

    def _eval_l22_at_l23_out(bits_22: list[int]) -> float:
        pm_q = {k: w.clone() for k, w in v22_meta["weights"].items()}
        for g_i, (k, _, r_idx) in enumerate(sl_22_all):
            dq, _ = _block128_quantize_dequantize_fp32_clean(v22_meta["weights"][k][r_idx], int(bits_22[g_i]))
            pm_q[k][r_idx] = dq
        with torch.no_grad():
            errs = []
            for c in eval46_ctxs:
                xc = captures[c]["in22"]
                y22_ref, _ = _forward_gdn_layer(xc, v22_meta, v22_meta["weights"], mode="full")
                y23_ref, _ = _forward_attn_layer(y22_ref, v23_meta, v23_meta["weights"], mode="full")
                y22_q, _ = _forward_gdn_layer(xc, v22_meta, pm_q, mode="full")
                y23_q, _ = _forward_attn_layer(y22_q, v23_meta, v23_meta["weights"], mode="full")
                errs.append(float((y23_q - y23_ref).norm().item() / max(y23_ref.norm().item(), 1e-12)))
            return float(np.mean(errs))

    err23_unif3 = _eval_l22_at_l23_out([3] * len(sl_22_all))
    err23_loc3 = _eval_l22_at_l23_out(dp_loc3["bits"])
    err23_ds3 = _eval_l22_at_l23_out(dp_ds3["bits"])

    # ==========================================================================
    # PART 5: Expanded Holomorphic Complex-Step Atlas (`QWEN38-HOLOMORPHIC-COMPLEX-STEP-ATLAS-1`)
    # ==========================================================================
    ln22_in_np = v22_meta["ln_in"].numpy().astype(np.float64)
    ln22_post_np = v22_meta["ln_post"].numpy().astype(np.float64)
    conv22_np = v22_meta["conv1d"].numpy().astype(np.float64)[:, 0, :]
    dtb22_np = v22_meta["dt_bias"].numpy().astype(np.float64)
    abase22_np = np.exp(v22_meta["A_log"].numpy().astype(np.float64))
    norm22_np = v22_meta["norm"].numpy().astype(np.float64)
    w22_np = {k: v.numpy() for k, v in w_chain_64[0].items()}

    ln23_in_np = v23_meta["ln_in"].numpy().astype(np.float64)
    ln23_post_np = v23_meta["ln_post"].numpy().astype(np.float64)
    gq23_np = v23_meta["q_norm"].numpy().astype(np.float64)
    gk23_np = v23_meta["k_norm"].numpy().astype(np.float64)
    w23_np = {k: v.numpy() for k, v in w_chain_64[1].items()}

    def _l22_complex_np(x_seq_c: np.ndarray, holomorphic: bool) -> np.ndarray:
        norm_fn = _holo_rms_norm_np if holomorphic else _nonholo_naive_rms_norm_np
        s = x_seq_c.shape[0]
        u_in = norm_fn(x_seq_c, ln22_in_np)
        qkv_pre = u_in @ w22_np["linear_attn.in_proj_qkv"].T
        padded = np.vstack([np.zeros((3, 10240), dtype=np.complex128), qkv_pre])
        qkv_conv = (
            padded[0:s] * conv22_np[:, 0]
            + padded[1 : s + 1] * conv22_np[:, 1]
            + padded[2 : s + 2] * conv22_np[:, 2]
            + padded[3 : s + 3] * conv22_np[:, 3]
        )
        qkv_c = _holo_silu_np(qkv_conv)
        if holomorphic:
            q = _holo_l2_norm_np(qkv_c[:, :2048].reshape(s, 16, 128)) / math.sqrt(128.0)
            k = _holo_l2_norm_np(qkv_c[:, 2048:4096].reshape(s, 16, 128))
        else:
            qr = qkv_c[:, :2048].reshape(s, 16, 128)
            kr = qkv_c[:, 2048:4096].reshape(s, 16, 128)
            q = (qr / np.sqrt(np.sum(np.abs(qr) ** 2, axis=-1, keepdims=True) + 1e-6)) / math.sqrt(128.0)
            k = kr / np.sqrt(np.sum(np.abs(kr) ** 2, axis=-1, keepdims=True) + 1e-6)
        v = qkv_c[:, 4096:].reshape(s, 48, 128)
        z = (u_in @ w22_np["linear_attn.in_proj_z"].T).reshape(s, 48, 128)
        beta = _holo_sigmoid_np(u_in @ w22_np["linear_attn.in_proj_b"].T)
        gg = np.exp(-abase22_np[None, :] * _holo_softplus_np((u_in @ w22_np["linear_attn.in_proj_a"].T) + dtb22_np[None, :]))
        st = np.zeros((48, 128, 128), dtype=np.complex128)
        ys = []
        for t in range(s):
            st = gg[t, :, None, None] * st
            kt = np.repeat(k[t], 3, axis=0)
            qt = np.repeat(q[t], 3, axis=0)
            mem = np.einsum("hvk,hk->hv", st, kt)
            st = st + np.einsum("hv,hk->hvk", beta[t, :, None] * (v[t] - mem), kt)
            ys.append(np.einsum("hvk,hk->hv", st, qt))
        pre_out = (_holo_silu_np(z) * norm_fn(np.stack(ys, axis=0), norm22_np)).reshape(s, 6144)
        h_mid = x_seq_c + (pre_out @ w22_np["linear_attn.out_proj"].T)
        u_mlp = norm_fn(h_mid, ln22_post_np)
        pre_down = _holo_silu_np(u_mlp @ w22_np["mlp.gate_proj"].T) * (u_mlp @ w22_np["mlp.up_proj"].T)
        return h_mid + (pre_down @ w22_np["mlp.down_proj"].T)

    def _l23_complex_np(x_seq_c: np.ndarray, holomorphic: bool) -> np.ndarray:
        norm_fn = _holo_rms_norm_np if holomorphic else _nonholo_naive_rms_norm_np
        s = x_seq_c.shape[0]
        u_in = norm_fn(x_seq_c, ln23_in_np)
        qg = (u_in @ w23_np["self_attn.q_proj"].T).reshape(s, 24, 512)
        qr, gate = qg[:, :, :256], qg[:, :, 256:]
        kr = (u_in @ w23_np["self_attn.k_proj"].T).reshape(s, 4, 256)
        v = (u_in @ w23_np["self_attn.v_proj"].T).reshape(s, 4, 256)
        q = _holo_partial_rope_np(norm_fn(qr, gq23_np))
        k = _holo_partial_rope_np(norm_fn(kr, gk23_np))
        k_rep = np.repeat(k, 6, axis=1)
        v_rep = np.repeat(v, 6, axis=1)
        sc = np.einsum("shd,thd->hst", q, k_rep) / math.sqrt(256.0)
        cmask = np.triu(np.ones((s, s), dtype=bool), k=1)
        sc[:, cmask] = -1e30 + 0.0j
        sc_shift = sc - np.max(np.real(sc), axis=-1, keepdims=True)
        ex = np.exp(sc_shift)
        probs = ex / np.sum(ex, axis=-1, keepdims=True)
        ctx = np.einsum("hst,thd->shd", probs, v_rep)
        pre_o = (ctx * _holo_sigmoid_np(gate)).reshape(s, 6144)
        h_mid = x_seq_c + (pre_o @ w23_np["self_attn.o_proj"].T)
        u_mlp = norm_fn(h_mid, ln23_post_np)
        pre_down = _holo_silu_np(u_mlp @ w23_np["mlp.gate_proj"].T) * (u_mlp @ w23_np["mlp.up_proj"].T)
        return h_mid + (pre_down @ w23_np["mlp.down_proj"].T)

    # 5A. All 7 contexts (`corpus` window [:24] + `prefix0..5`) + early/mid/final & cross-token causal perturbations:
    rng_h = np.random.default_rng(20261220)
    v_gauss = rng_h.standard_normal(5120)
    v_gauss /= float(np.linalg.norm(v_gauss))
    h_ref = 1e-12

    context_holo_rows: list[dict[str, Any]] = []
    for ctx in ctx_names:
        xb64 = captures[ctx]["in22"][:, : min(24, int(captures[ctx]["in22"].shape[1])), :].to(torch.float64)
        s_len = int(xb64.shape[1])
        for pos_label, t_in, t_out in (
            ("early_same_tok", 1, 1),
            ("final_same_tok", s_len - 1, s_len - 1),
            ("causal_cross_tok_early_to_final", 1, s_len - 1),
        ):
            def _pair_jvp(d_v: torch.Tensor, ti: int = t_in, to: int = t_out, xb: torch.Tensor = xb64) -> torch.Tensor:
                xm = xb.clone()
                xm[0, ti, :] = xb[0, ti, :] + d_v
                y22, _ = _forward_gdn_layer(xm, v22_meta, w_chain_64[0], mode="full")
                y23, _ = _forward_attn_layer(y22, v23_meta, w_chain_64[1], mode="full")
                return y23[0, to, :]

            _, jvp_pt = torch.autograd.functional.jvp(_pair_jvp, (z0_tok,), (torch.from_numpy(v_gauss),))
            j_true = jvp_pt.detach().numpy()

            xc = xb64[0].numpy().astype(np.complex128)
            xc[t_in] += 1j * h_ref * v_gauss
            cs_holo = np.imag(_l23_complex_np(_l22_complex_np(xc, True), True)[t_out]) / h_ref
            cs_naive = np.imag(_l23_complex_np(_l22_complex_np(xc, False), False)[t_out]) / h_ref

            context_holo_rows.append(
                {
                    "context": ctx,
                    "probe_kind": pos_label,
                    "t_in": t_in,
                    "t_out": t_out,
                    "holomorphic_2layer_rel_err": float(np.linalg.norm(cs_holo - j_true) / max(float(np.linalg.norm(j_true)), 1e-18)),
                    "naive_nonholomorphic_2layer_rel_err": float(
                        np.linalg.norm(cs_naive - j_true) / max(float(np.linalg.norm(j_true)), 1e-18)
                    ),
                }
            )

    # 5B. 5 Direction Classes on Composed `L22 -> L23` (`prefix0`, token 13), highlighting Radial `x_t / ||x_t||`!
    xb_p0 = x_chain_64[0]
    xt_vec = xb_p0[0, t_tok].numpy()
    v_radial = xt_vec / float(np.linalg.norm(xt_vec))
    v_top1 = v_list[0][:, 0]
    v_top6 = v_list[0][:, 5]
    v_sparse = np.zeros(5120, dtype=np.float64)
    v_sparse[0] = 1.0

    direction_rows: list[dict[str, Any]] = []
    for d_name, v_d in (
        ("D1_Random_Gaussian", v_gauss),
        ("D2_Top1_Right_Singular_v1", v_top1),
        ("D3_Sixth_Right_Singular_v6", v_top6),
        ("D4_RMSNorm_Radial_Parallel_x_over_normx", v_radial),
        ("D5_Coordinate_Sparse_e0", v_sparse),
    ):
        def _p0_pair(dv: torch.Tensor) -> torch.Tensor:
            xm = xb_p0.clone()
            xm[0, t_tok, :] = xb_p0[0, t_tok, :] + dv
            y22, _ = _forward_gdn_layer(xm, v22_meta, w_chain_64[0], mode="full")
            return _forward_attn_layer(y22, v23_meta, w_chain_64[1], mode="full")[0][0, t_tok, :]

        _, j_pt = torch.autograd.functional.jvp(_p0_pair, (z0_tok,), (torch.from_numpy(v_d),))
        jt = j_pt.detach().numpy()
        xc = xb_p0[0].numpy().astype(np.complex128)
        xc[t_tok] += 1j * h_ref * v_d
        ch = np.imag(_l23_complex_np(_l22_complex_np(xc, True), True)[t_tok]) / h_ref
        cn = np.imag(_l23_complex_np(_l22_complex_np(xc, False), False)[t_tok]) / h_ref
        direction_rows.append(
            {
                "direction": d_name,
                "holomorphic_rel_err": float(np.linalg.norm(ch - jt) / max(float(np.linalg.norm(jt)), 1e-18)),
                "naive_abs2_rel_err": float(np.linalg.norm(cn - jt) / max(float(np.linalg.norm(jt)), 1e-18)),
            }
        )

    # 5C. All 10 Individual Sub-Operator Boundaries Qualified Separate from Composed Blocks (`h = 1e-12`, oblique radial+tangent probe):
    subop_rows: list[dict[str, Any]] = []
    x128_np = xt_vec[:128].copy()
    v128_rand = rng_h.standard_normal(128)
    v128 = 0.6 * (x128_np / float(np.linalg.norm(x128_np))) + 0.8 * (v128_rand / float(np.linalg.norm(v128_rand)))

    def _qual_subop(name: str, pt_fn: Any, holo_fn: Any, naive_fn: Any, x_np: np.ndarray, v_np: np.ndarray) -> None:
        xt = torch.from_numpy(x_np)
        vt = torch.from_numpy(v_np)
        _, jv = torch.autograd.functional.jvp(pt_fn, (xt,), (vt,))
        jr = jv.detach().numpy().reshape(-1)
        zc = x_np.astype(np.complex128) + 1j * h_ref * v_np
        gh = (np.imag(holo_fn(zc)) / h_ref).reshape(-1)
        gn = (np.imag(naive_fn(zc)) / h_ref).reshape(-1)
        subop_rows.append(
            {
                "sub_operator": name,
                "holomorphic_rel_err": float(np.linalg.norm(gh - jr) / max(float(np.linalg.norm(jr)), 1e-18)),
                "naive_or_alt_rel_err": float(np.linalg.norm(gn - jr) / max(float(np.linalg.norm(jr)), 1e-18)),
            }
        )

    w128_g = ln22_in_np[:128]
    _qual_subop(
        "S01_RMSNorm_Radial",
        lambda x: _rms_norm_pt(x, torch.from_numpy(w128_g)),
        lambda z: _holo_rms_norm_np(z, w128_g),
        lambda z: _nonholo_naive_rms_norm_np(z, w128_g),
        xt_vec[:128],
        v128,
    )
    _qual_subop(
        "S02_GDN_L2Norm",
        lambda x: _l2_norm_pt(x),
        lambda z: _holo_l2_norm_np(z),
        lambda z: z / np.sqrt(np.sum(np.abs(z) ** 2, axis=-1, keepdims=True) + 1e-6),
        xt_vec[:128],
        v128,
    )
    x_seq4 = xb_p0[0, :4, :64].numpy()
    v_seq4 = rng_h.standard_normal(x_seq4.shape)
    cw64 = conv22_np[:64, :]
    _qual_subop(
        "S03_GDN_CausalConv1d_SiLU",
        lambda x: F.silu(F.conv1d(F.pad(x.T[None], (3, 0)), torch.from_numpy(cw64[:, None, :]), groups=64))[0].T,
        lambda z: _holo_silu_np(
            np.vstack([np.zeros((3, 64), dtype=np.complex128), z])[0:4] * cw64[:, 0]
            + np.vstack([np.zeros((3, 64), dtype=np.complex128), z])[1:5] * cw64[:, 1]
            + np.vstack([np.zeros((3, 64), dtype=np.complex128), z])[2:6] * cw64[:, 2]
            + np.vstack([np.zeros((3, 64), dtype=np.complex128), z])[3:7] * cw64[:, 3]
        ),
        lambda z: _holo_silu_np(
            np.vstack([np.zeros((3, 64), dtype=np.complex128), z])[0:4] * cw64[:, 0]
            + np.vstack([np.zeros((3, 64), dtype=np.complex128), z])[1:5] * cw64[:, 1]
            + np.vstack([np.zeros((3, 64), dtype=np.complex128), z])[2:6] * cw64[:, 2]
            + np.vstack([np.zeros((3, 64), dtype=np.complex128), z])[3:7] * cw64[:, 3]
        ),
        x_seq4,
        v_seq4,
    )
    ab48 = abase22_np[:48]
    dt48 = dtb22_np[:48]
    _qual_subop(
        "S04_GDN_Softplus_ExpDecayGate",
        lambda x: torch.exp(-torch.from_numpy(ab48) * F.softplus(x + torch.from_numpy(dt48))),
        lambda z: np.exp(-ab48 * _holo_softplus_np(z + dt48)),
        lambda z: np.exp(-ab48 * _holo_softplus_np(z + dt48)),
        xt_vec[:48],
        rng_h.standard_normal(48),
    )
    # S05: GDN 2-step recurrent rank-1 state update
    def _gdn_rec_pt(kv_in: torch.Tensor) -> torch.Tensor:
        k_t = kv_in[:, :16]
        v_t = kv_in[:, 16:32]
        q_t = kv_in[:, 32:48]
        st = torch.zeros((16, 16), dtype=kv_in.dtype)
        outs = []
        for t in range(kv_in.shape[0]):
            st = 0.85 * st + torch.outer(0.6 * (v_t[t] - st @ k_t[t]), k_t[t])
            outs.append(st @ q_t[t])
        return torch.stack(outs, dim=0)

    def _gdn_rec_np(kv_c: np.ndarray) -> np.ndarray:
        k_t, v_t, q_t = kv_c[:, :16], kv_c[:, 16:32], kv_c[:, 32:48]
        st = np.zeros((16, 16), dtype=np.complex128)
        outs = []
        for t in range(kv_c.shape[0]):
            st = 0.85 * st + np.outer(0.6 * (v_t[t] - st @ k_t[t]), k_t[t])
            outs.append(st @ q_t[t])
        return np.stack(outs, axis=0)

    _qual_subop(
        "S05_GDN_RecurrentStateUpdate",
        _gdn_rec_pt,
        _gdn_rec_np,
        _gdn_rec_np,
        xb_p0[0, :4, :48].numpy(),
        rng_h.standard_normal((4, 48)),
    )
    # S06: QK RMSNorm + Partial RoPE
    xr_in = xb_p0[0, :4, :256].numpy().reshape(4, 1, 256)
    vr_rand = rng_h.standard_normal(xr_in.shape)
    vr_in = 0.6 * (xr_in / float(np.linalg.norm(xr_in))) + 0.8 * (vr_rand / float(np.linalg.norm(vr_rand)))
    _qual_subop(
        "S06_FullAttn_QKRMSNorm_PartialRoPE",
        lambda x: _apply_partial_rope_pt(_rms_norm_pt(x[None], torch.from_numpy(gq23_np)), torch.arange(4, dtype=torch.float64)[None])[0],
        lambda z: _holo_partial_rope_np(_holo_rms_norm_np(z, gq23_np)),
        lambda z: _holo_partial_rope_np(_nonholo_naive_rms_norm_np(z, gq23_np)),
        xr_in,
        vr_in,
    )
    # S07: Causal Holomorphic Softmax
    xs_in = rng_h.standard_normal((4, 4))
    cm4 = np.triu(np.ones((4, 4), dtype=bool), k=1)
    _qual_subop(
        "S07_Causal_Holomorphic_Softmax",
        lambda x: torch.softmax(x.masked_fill(torch.from_numpy(cm4), -1e30), dim=-1),
        lambda z: (
            lambda zz: np.exp(zz - np.max(np.real(zz), axis=-1, keepdims=True))
            / np.sum(np.exp(zz - np.max(np.real(zz), axis=-1, keepdims=True)), axis=-1, keepdims=True)
        )(np.where(cm4, -1e30 + 0.0j, z)),
        lambda z: (
            lambda zz: np.exp(zz - np.max(np.real(zz), axis=-1, keepdims=True))
            / np.sum(np.exp(zz - np.max(np.real(zz), axis=-1, keepdims=True)), axis=-1, keepdims=True)
        )(np.where(cm4, -1e30 + 0.0j, z)),
        xs_in,
        rng_h.standard_normal((4, 4)),
    )
    # S08: Sigmoid Output Gate
    _qual_subop(
        "S08_Attn_Sigmoid_OutputGate",
        lambda x: x[:32] * torch.sigmoid(x[32:]),
        lambda z: z[:32] * _holo_sigmoid_np(z[32:]),
        lambda z: z[:32] * _holo_sigmoid_np(z[32:]),
        xt_vec[:64],
        rng_h.standard_normal(64),
    )
    # S09: SwiGLU MLP Subblock (L23)
    v_s09 = 0.6 * v_radial + 0.8 * v_gauss
    _qual_subop(
        "S09_L23_SwiGLU_MLP_Complete",
        lambda x: (
            lambda u: (F.silu(u @ w_chain_64[1]["mlp.gate_proj"].T) * (u @ w_chain_64[1]["mlp.up_proj"].T))
            @ w_chain_64[1]["mlp.down_proj"].T
        )(_rms_norm_pt(x[None, :], v23_meta["ln_post"].to(torch.float64)))[0],
        lambda z: (
            lambda u: (_holo_silu_np(u @ w23_np["mlp.gate_proj"].T) * (u @ w23_np["mlp.up_proj"].T))
            @ w23_np["mlp.down_proj"].T
        )(_holo_rms_norm_np(z[None, :], ln23_post_np))[0],
        lambda z: (
            lambda u: (_holo_silu_np(u @ w23_np["mlp.gate_proj"].T) * (u @ w23_np["mlp.up_proj"].T))
            @ w23_np["mlp.down_proj"].T
        )(_nonholo_naive_rms_norm_np(z[None, :], ln23_post_np))[0],
        xt_vec,
        v_s09,
    )
    # S10: Composed 2-Layer Hybrid Pair L22 -> L23
    subop_rows.append(
        {
            "sub_operator": "S10_Composed_Hybrid_L22_to_L23",
            "holomorphic_rel_err": direction_rows[3]["holomorphic_rel_err"],
            "naive_or_alt_rel_err": direction_rows[3]["naive_abs2_rel_err"],
        }
    )

    # 5D. Local Analyticity Radius Breakdown Sweep (`sum(z_j^2) + eps = 0` branch point at `h_* = sqrt(||x||^2 + d*eps)`
    # when `v _|_ x` and `||v|| = ||x||`! Verify O(h^2) convergence for `h << h_*` and breakdown past `h >= h_*`!):
    x_br = xt_vec.copy()
    x_norm = float(np.linalg.norm(x_br))
    v_orth = v_gauss - (float(np.dot(v_gauss, x_br)) / (x_norm**2)) * x_br
    v_orth = v_orth * (x_norm / float(np.linalg.norm(v_orth)))  # ||v_orth|| == ||x_br||, <x, v_orth> == 0!
    # For z = x + i h v_orth, mean(z^2) + eps = (||x||^2 / d)*(1 - h^2) + eps => exact branch cut at h_* = sqrt(1 + d*eps/||x||^2) ~ 1.0!
    h_branch_exact = math.sqrt(1.0 + (5120.0 * 1e-6) / (x_norm**2))
    _, j_orth_pt = torch.autograd.functional.jvp(
        lambda x: _rms_norm_pt(x, torch.from_numpy(ln23_in_np)),
        (torch.from_numpy(x_br),),
        (torch.from_numpy(v_orth),),
    )
    j_orth_ref = j_orth_pt.detach().numpy()
    analyticity_radius_rows: list[dict[str, Any]] = []
    for h_sw in (1e-12, 1e-6, 1e-3, 1e-1, 0.5, 0.99, 1.05):
        zc = x_br.astype(np.complex128) + 1j * h_sw * v_orth
        cs_est = np.imag(_holo_rms_norm_np(zc, ln23_in_np)) / h_sw
        rel_e = float(np.linalg.norm(cs_est - j_orth_ref) / float(np.linalg.norm(j_orth_ref)))
        analyticity_radius_rows.append(
            {
                "h_over_h_branch": round(h_sw / h_branch_exact, 12),
                "within_analytic_disk": bool(h_sw < h_branch_exact),
                "complex_step_rel_err": rel_e,
            }
        )

    # 5E. Wall-clock comparison on L23 (`prefix0`, 14 tokens): Complex-Step 1-dir JVP vs Autograd 1-dir JVP vs Autograd 1-dir VJP:
    t0_cs = time.perf_counter()
    for _ in range(3):
        xc = x_chain_64[1][0].numpy().astype(np.complex128)
        xc[t_tok] += 1j * h_ref * v_gauss
        _ = np.imag(_l23_complex_np(xc, True)[t_tok]) / h_ref
    cs_wall_ms = ((time.perf_counter() - t0_cs) / 3.0) * 1000.0

    t0_jvp = time.perf_counter()
    for _ in range(3):
        _ = jvp23(v_gauss)
    jvp_wall_ms = ((time.perf_counter() - t0_jvp) / 3.0) * 1000.0

    t0_vjp = time.perf_counter()
    for _ in range(3):
        _ = vjp23(v_gauss)
    vjp_wall_ms = ((time.perf_counter() - t0_vjp) / 3.0) * 1000.0

    max_holo_all = max(
        max(r["holomorphic_2layer_rel_err"] for r in context_holo_rows),
        max(r["holomorphic_rel_err"] for r in direction_rows),
        max(r["holomorphic_rel_err"] for r in subop_rows),
    )

    return {
        "readonly_provenance": {
            "armc_manifest_sha256": arm_c.manifest_sha256,
            "vendor_shards_inspected": ["model-00007-of-00018.safetensors", "model-00018-of-00018.safetensors"],
            "production_weights_or_serving_modified": False,
        },
        "expanded_454token_per_token_and_context_parity": {
            "total_tokens": 454,
            "vendor_l22_max_context_rel_l2": max_vendor_ctx_l22,
            "vendor_l22_max_per_token_rel_l2": max_vendor_tok_l22,
            "vendor_l23_max_context_rel_l2": max_vendor_ctx_l23,
            "vendor_l23_max_per_token_rel_l2": max_vendor_tok_l23,
            "armc_l22_max_per_token_rel_l2": max_armc_tok_l22,
            "armc_l23_max_per_token_rel_l2": max_armc_tok_l23,
            "all_454_per_token_parity_under_1e5": bool(max_vendor_tok_l22 < 1e-5 and max_vendor_tok_l23 < 1e-5),
            "rows": parity_rows,
        },
        "all_64layer_tier0_weight_kl_census": {
            "layers_censused": 64,
            "linear_projections_censused": total_projections_censused,
            "census_wall_s": round(census_wall_s, 3),
            "mean_full_attn_16layers_tier0_kl_nats": round(float(np.mean(full_attn_kls)), 6),
            "mean_gdn_48layers_tier0_kl_nats": round(float(np.mean(gdn_attn_kls)), 6),
            "mean_swiglu_64layers_tier0_kl_nats": round(float(np.mean(swiglu_kls)), 6),
            "full_attn_vs_swiglu_tier0_kl_ratio_x": round(
                float(np.mean(full_attn_kls)) / max(float(np.mean(swiglu_kls)), 1e-12), 2
            ),
            "depth_band_summary": depth_band_rows,
            "per_layer_rows": per_layer_compact,
        },
        "multilayer_3tier_routed_atlas_and_wrpr_repair": {
            "boundaries_evaluated": len(multilayer_rows),
            "vjp_boundaries_probed": vjp_boundaries_probed - 3,  # exclude 3 calibration-sweep reruns
            "vjp_boundaries_skipped_zero_backward_cost": vjp_boundaries_skipped_by_tier01,
            "multilayer_rows": multilayer_rows,
            "calibration_token_count_sweep_l23_attn": cal_sweep_rows,
            "mlp_math_reason_vs_chat_know_col_energy_kl_nats": round(kl_math_vs_chat_cols, 6),
            "cold_wrpr_l23_vproj_residual_repair": {
                "uniform_4bit_bytes": len(blob_v4_plain),
                "wrpr_4bit_plus_task_rank32_bytes": len(blob_v4_task32),
                "uniform_5bit_bytes": len(blob_v5_plain),
                "uniform_4bit_l23_attn_corpus356_rel_l2": round(vproj_err_4b, 6),
                "wrpr_4bit_plus_task_rank32_corpus356_rel_l2": round(vproj_err_rep32, 6),
                "uniform_5bit_corpus356_rel_l2": round(vproj_err_5b, 6),
                "wrpr_bytes_saved_vs_5bit_pct": round(100.0 * (1.0 - len(blob_v4_task32) / float(len(blob_v5_plain))), 2),
                "wrpr_gain_over_4bit_x": round(vproj_err_4b / max(vproj_err_rep32, 1e-12), 4),
            },
        },
        "interlayer_singular_subspace_transport_0": {
            "dense_128x128_control_max_sv_abs_err": dense_ctrl_max_sv_err,
            "l22_reconciled_converged_top6_sv": [round(x, 6) for x in l22_seed_a["singular_values"]],
            "l22_multi_seed_top3_max_diff": l22_seed_spread,
            "l22_iter8_vs_iter16_top3_max_diff": float(
                np.max(np.abs(np.array(l22_iter8["singular_values"][:3]) - np.array(l22_seed_a["singular_values"][:3])))
            ),
            "six_layer_chain_svd_rows": chain_svd_results,
            "adjacent_principal_angles": principal_angle_rows,
            "composed_6layer_L22_to_L27_top3_sv": [round(x, 6) for x in chain6_svd["singular_values"]],
            "naive_product_of_6_layer_sigma1": round(prod_sigma1, 6),
            "submultiplicative_6layer_ratio": round(chain6_svd["singular_values"][0] / max(prod_sigma1, 1e-12), 6),
            "recursive_downstream_pullback_L22_into_L23_3bit_test": {
                "l23_out_err_from_l22_uniform_3bit": round(err23_unif3, 6),
                "l23_out_err_from_l22_local_metric_dp": round(err23_loc3, 6),
                "l23_out_err_from_l22_downstream_pullback_dp": round(err23_ds3, 6),
                "downstream_pullback_improves_over_local": bool(err23_ds3 <= err23_loc3),
            },
        },
        "holomorphic_complex_step_atlas_1": {
            "max_holomorphic_rel_err_across_all_contexts_dirs_subops": max_holo_all,
            "all_holomorphic_checks_under_1e11": bool(max_holo_all < 1e-11),
            "radial_direction_naive_abs2_failure_rel_err": direction_rows[3]["naive_abs2_rel_err"],
            "seven_context_and_cross_token_rows": context_holo_rows,
            "five_direction_class_rows": direction_rows,
            "ten_suboperator_boundary_rows": subop_rows,
            "rmsnorm_complex_branch_radius_sweep": {
                "exact_branch_radius_h_star": round(h_branch_exact, 8),
                "rows": analyticity_radius_rows,
            },
            "directional_probe_wall_clock_ms": {
                "complex_step_numpy_1dir_jvp_ms": round(cs_wall_ms, 3),
                "autograd_fp64_1dir_jvp_ms": round(jvp_wall_ms, 3),
                "autograd_fp64_1dir_vjp_ms": round(vjp_wall_ms, 3),
            },
        },
    }
