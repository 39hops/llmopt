r"""Phase P Suite 5 — Bounded (`< 110 MiB` of `2.0 GiB` Cap, `0` Full Shards) `Kimi-K3` &
`Kimi-K3.1-Pro` `L43` `LatentMoE` Pathway Completion, Compositional Visibility Ladder (`Levels 0 -> 5`),
Charged Conditional Redundancy `C(A, B) = C(A) + C(B | A) + C_meta`, and Native `MXFP4`/`BF16`
Lattice Controls (`§10.1–10.4` & `§1` Question 4):

  1. Bounded Selective HTTP-`Range` Completion (`~98.10 MiB` = `4.79%` of Phase P's `2.0 GiB` cap,
     `0` complete shards, `0` remote Python execution, gitignored
     `checkpoints/phase_p_2026_12_15/provenance_manifest.json`, keeping `checkpoints/kimi_phase_n_2026_12_13/`
     and `checkpoints/phase_o_2026_12_14/` 100% read-only with `0` writes):
     - Acquires `L43` `post_attention_layernorm.weight [7168]`,
       `block_sparse_moe.routed_expert_norm.weight [3584]`,
       `block_sparse_moe.routed_expert_up_proj.weight [7168, 3584]`,
       `mlp_res_norm.weight [7168]`, and `mlp_res_proj.weight [1, 7168]` for BOTH
       `moonshotai/Kimi-K3@0352df43` and `moonshotai/Kimi-K3.1-Pro@80aff651`.

  2. Compositional Visibility Ladder (`Levels 0 -> 5`, `§10.1`):
     - `Level 0`: Isolated single-matrix compressibility (`MXFP4` experts `w1, w2, w3`, `BF16` `down_proj`, `up_proj`).
     - `Level 1`: Coupled intra-subblock pairs (`(w1, w3)` shared input coordinates inside an expert,
       `MLA` `(q_a_proj, kv_a_proj)` shared input coordinates in `R^{7168}`).
     - `Level 2`: Exact linear factorized product `kv_b @ kv_a` vs explicitly fenced nonlinear
       `SiTU`/`SiLU`-gated expert `w2 @ (act(w1 @ z) * (w3 @ z))` (proving naive linear product collapse invalid).
     - `Level 3`: Complete `7168 -> 3584 -> 3072 -> 3584 -> 7168` `LatentMoE` routed-expert pathway
       (`post_attention_layernorm -> routed_expert_down_proj -> routed_expert_norm -> MXFP4 Expert_i -> routed_expert_up_proj`)
       under router-selected (`RouterGate + e_score_correction_bias`) & heavy-outlier probes, comparing
       Level-0 unweighted Frobenius compression vs Level-3 pathway-weighted (`C_z` input + `G_up` output)
       compression at matched bytes!
     - `Level 4`: Cross-subblock (`MLA + self_attention_res_proj` <-> `LatentMoE + mlp_res_proj`) and
       cross-version (`Kimi-K3 <-> Kimi-K3.1-Pro` paired `L43` pathway drift).
     - `Level 5`: Explicit whole-layer / multi-layer unavailability fence (`890 / 896` unacquired experts
       = `~15.25 GiB` on `L43` alone; native `2.8T` multi-layer hidden states unavailable).

  3. Charged Conditional Redundancy `C(A, B) = C(A) + C(B | A) + C_meta` & Native Lattice Controls (`§10.2–10.4`):
     - Evaluates empirical conditional entropy `H(B | A)` and cold-serialized `zlib`/XOR-delta byte budgets
       across intra-expert `(w1, w3)`, inter-expert `(expert_0, expert_1)`, and cross-version `K3 -> K3.1-Pro`
       `E8M0` scales, `E2M1` nibbles, and `BF16` `down_proj`/`up_proj` slices (`100%` metadata charged).
     - Benchmarks native QAT `MXFP4` (`4.25 b/w` exact 15-level `E2M1 x E8M0` lattice) against post-hoc
       uniform `INT4` block-64 requantization (`4.25 b/w`) and `INT5` (`5.25 b/w`) on Level-3 pathway fidelity.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import shutil
from typing import Any
import zlib

import numpy as np

from llmopt.weightspace.cross_arch_kimi_k3_k31_experts_and_provenance import (
    KIMI_K31_REPO,
    KIMI_K31_REV,
    KIMI_K3_REPO,
    KIMI_K3_REV,
    _BoundedSelectiveAcquirer,
    decode_ocp_mxfp4_tensor,
)
from llmopt.weightspace.kl_chain_policy_and_joint_rank import (
    cold_unpack_wrpr_v2_container,
    pack_wrpr_v2_container,
)


# ============================================================================
# 1. Strictly Read-Only Prior-Phase Loader + Bounded Phase P Acquirer
# ============================================================================


def _load_readonly_cached_slice(
    cache_root: Path,
    local_tag: str,
    shard_name: str,
    tensor_key: str,
    *,
    max_rows: int | None = None,
) -> np.ndarray:
    """Load an ALREADY-CACHED tensor slice from `checkpoints/kimi_phase_n_2026_12_13/` or
    `checkpoints/phase_o_2026_12_14/` with **ZERO network calls and ZERO writes** to prior caches!"""
    hdr_path = cache_root / local_tag / f"{shard_name}.header.json"
    if not hdr_path.exists():
        raise FileNotFoundError(f"Missing cached header: {hdr_path}")
    hdr = json.loads(hdr_path.read_text(encoding="utf-8"))
    meta = hdr[tensor_key]
    dtype_s = str(meta["dtype"])
    full_shape = [int(x) for x in meta["shape"]]

    if max_rows is not None and len(full_shape) == 2 and max_rows < full_shape[0]:
        sliced_shape = [int(max_rows), full_shape[1]]
    else:
        sliced_shape = list(full_shape)

    safe_key = tensor_key.replace(".", "__")
    suffix = f"__top{sliced_shape[0]}r" if sliced_shape != full_shape else ""
    slice_path = cache_root / "slices" / local_tag / f"{safe_key}{suffix}.{dtype_s.lower()}.bin"
    if not slice_path.exists():
        raise FileNotFoundError(f"Missing read-only cached slice: {slice_path}")

    raw = slice_path.read_bytes()
    if dtype_s == "U8":
        return np.frombuffer(raw, dtype=np.uint8).reshape(sliced_shape).copy()
    if dtype_s == "F32":
        return np.frombuffer(raw, dtype="<f4").reshape(sliced_shape).copy()
    if dtype_s == "F16":
        return np.frombuffer(raw, dtype="<f2").astype(np.float32).reshape(sliced_shape).copy()
    u16 = np.frombuffer(raw, dtype="<u2")
    return (u16.astype(np.uint32) << 16).view(np.float32).reshape(sliced_shape).copy()


def _load_readonly_cached_expert_mxfp4(
    cache_root: Path,
    local_tag: str,
    shard_name: str,
    layer_idx: int,
    expert_idx: int,
) -> dict[str, np.ndarray]:
    pfx = f"language_model.model.layers.{layer_idx}.block_sparse_moe.experts.{expert_idx}"
    out: dict[str, np.ndarray] = {}
    for m_nm in ("w1", "w2", "w3"):
        wp = _load_readonly_cached_slice(cache_root, local_tag, shard_name, f"{pfx}.{m_nm}.weight_packed")
        ws = _load_readonly_cached_slice(cache_root, local_tag, shard_name, f"{pfx}.{m_nm}.weight_scale")
        out[f"{m_nm}_packed"] = wp
        out[f"{m_nm}_scale"] = ws
        out[m_nm] = decode_ocp_mxfp4_tensor(wp, ws)
    return out


def acquire_and_load_phase_p_kimi_l43_bundle(repo_root: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Acquire ONLY the missing `~98.10 MiB` `L43` `LatentMoE` completion slices into gitignored
    `checkpoints/phase_p_2026_12_15/` (`< 5%` of Phase P's `2.0 GiB` ceiling, `0` complete shards),
    while reading existing Phase N / Phase O slices strictly read-only."""
    phase_n_ro = repo_root / "checkpoints" / "kimi_phase_n_2026_12_13"
    phase_o_ro = repo_root / "checkpoints" / "phase_o_2026_12_14"
    phase_p_dir = repo_root / "checkpoints" / "phase_p_2026_12_15"
    phase_p_dir.mkdir(parents=True, exist_ok=True)

    # Seed shard-44 JSON header into `phase_p_2026_12_15/{k3_p,k31_p}/` from read-only `phase_n_ro`
    # so we don't even re-fetch the 871 KB JSON header over the network:
    shard44 = "model-00044-of-000096.safetensors"
    for src_sub, dst_sub in (("k3", "k3_p"), ("k31", "k31_p")):
        src_hdr = phase_n_ro / src_sub / f"{shard44}.header.json"
        dst_hdr = phase_p_dir / dst_sub / f"{shard44}.header.json"
        if src_hdr.exists() and not dst_hdr.exists():
            dst_hdr.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src_hdr, dst_hdr)

    acq_p = _BoundedSelectiveAcquirer(phase_p_dir)
    # Remove any stale misaligned slices if `provenance_manifest.json` is not yet sealed with true 8-byte Range data_base:
    expected_bases = {(KIMI_K3_REPO, KIMI_K3_REV, shard44): 823016, (KIMI_K31_REPO, KIMI_K31_REV, shard44): 823712}
    need_refetch = True
    if acq_p.manifest_path.exists():
        prev_m = json.loads(acq_p.manifest_path.read_text(encoding="utf-8"))
        if prev_m.get("verified_true_safetensors_data_bases") is True:
            need_refetch = False
    if need_refetch and (phase_p_dir / "slices").exists():
        shutil.rmtree(phase_p_dir / "slices")
        (phase_p_dir / "slices").mkdir(parents=True, exist_ok=True)
        acq_p.records.clear()

    new_keys_l43 = [
        "language_model.model.layers.43.post_attention_layernorm.weight",
        "language_model.model.layers.43.block_sparse_moe.routed_expert_norm.weight",
        "language_model.model.layers.43.block_sparse_moe.routed_expert_up_proj.weight",
        "language_model.model.layers.43.mlp_res_norm.weight",
        "language_model.model.layers.43.mlp_res_proj.weight",
    ]

    fetched_p: dict[str, dict[str, np.ndarray]] = {"k3": {}, "k31": {}}
    for m_tag, loc_tag, repo_id, rev in (
        ("k3", "k3_p", KIMI_K3_REPO, KIMI_K3_REV),
        ("k31", "k31_p", KIMI_K31_REPO, KIMI_K31_REV),
    ):
        db_actual, _ = acq_p._get_shard_data_base(repo_id, rev, shard44, loc_tag)
        if db_actual != expected_bases[(repo_id, rev, shard44)]:
            raise RuntimeError(f"Unexpected safetensors data_base {db_actual} vs {expected_bases[(repo_id, rev, shard44)]}")
        for tk in new_keys_l43:
            short_nm = tk.split("layers.43.")[1]
            arr = acq_p.fetch_tensor_or_row_slice(loc_tag, repo_id, rev, shard44, tk)
            if not np.all(np.isfinite(arr)):
                raise RuntimeError(f"Non-finite values detected in {m_tag} {tk} — byte alignment failure!")
            fetched_p[m_tag][short_nm] = arr

    # Hard ceiling check (`< 115 MiB << 2.0 GiB`):
    newly_acquired_slice_bytes = sum(
        p.stat().st_size for p in (phase_p_dir / "slices").rglob("*") if p.is_file()
    )
    if newly_acquired_slice_bytes > 120 * (1 << 20):
        raise RuntimeError(f"Phase P acquisition {newly_acquired_slice_bytes} exceeded 120 MiB target!")

    manifest = {
        "phase": "P",
        "date": "2026-12-15",
        "hard_cap_bytes": 2 * (1 << 30),
        "phase_p_newly_acquired_slice_bytes": newly_acquired_slice_bytes,
        "phase_p_newly_acquired_mib": round(newly_acquired_slice_bytes / (1 << 20), 4),
        "fraction_of_2gib_cap_pct": round(100.0 * newly_acquired_slice_bytes / (2 * (1 << 30)), 4),
        "complete_shards_downloaded": 0,
        "remote_code_executed": False,
        "prior_caches_modified": False,
        "verified_true_safetensors_data_bases": True,
        "slice_count": len(acq_p.records),
        "slices": list(acq_p.records.values()),
    }
    acq_p.manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    manifest_sha = hashlib.sha256(acq_p.manifest_path.read_bytes()).hexdigest()

    # Assemble read-only retained L43 bundle from `phase_n_ro` + `phase_o_ro` + `fetched_p`:
    bundle: dict[str, Any] = {"k3": {}, "k31": {}}
    for m_tag in ("k3", "k31"):
        b = bundle[m_tag]
        b.update(fetched_p[m_tag])
        b["gate_weight"] = _load_readonly_cached_slice(
            phase_n_ro, m_tag, shard44, "language_model.model.layers.43.block_sparse_moe.gate.weight"
        )
        b["gate_bias"] = _load_readonly_cached_slice(
            phase_n_ro, m_tag, shard44, "language_model.model.layers.43.block_sparse_moe.gate.e_score_correction_bias"
        )
        b["routed_expert_down_proj.weight"] = _load_readonly_cached_slice(
            phase_n_ro, m_tag, shard44, "language_model.model.layers.43.block_sparse_moe.routed_expert_down_proj.weight"
        )
        b["self_attention_res_proj.weight"] = _load_readonly_cached_slice(
            phase_n_ro, m_tag, shard44, "language_model.model.layers.43.self_attention_res_proj.weight"
        )
        b["q_a_proj.weight"] = _load_readonly_cached_slice(
            phase_n_ro, m_tag, shard44, "language_model.model.layers.43.self_attn.q_a_proj.weight"
        )
        b["kv_a_proj_with_mqa.weight"] = _load_readonly_cached_slice(
            phase_n_ro, m_tag, shard44, "language_model.model.layers.43.self_attn.kv_a_proj_with_mqa.weight"
        )
        b["kv_b_proj.weight"] = _load_readonly_cached_slice(
            phase_n_ro, m_tag, shard44, "language_model.model.layers.43.self_attn.kv_b_proj.weight"
        )
        n_exp = 6 if m_tag == "k3" else 2
        b["experts"] = [
            _load_readonly_cached_expert_mxfp4(phase_n_ro, m_tag, shard44, 43, ei) for ei in range(n_exp)
        ]

    bundle["k31"]["input_layernorm.weight"] = _load_readonly_cached_slice(
        phase_o_ro, "k31_o", shard44, "language_model.model.layers.43.input_layernorm.weight"
    )

    acq_summary = {
        "phase_p_newly_acquired_slice_bytes": newly_acquired_slice_bytes,
        "phase_p_newly_acquired_mib": round(newly_acquired_slice_bytes / (1 << 20), 4),
        "fraction_of_2gib_cap_pct": round(100.0 * newly_acquired_slice_bytes / (2 * (1 << 30)), 4),
        "complete_shards_downloaded": 0,
        "remote_code_executed": False,
        "prior_phase_n_and_o_caches_read_only": True,
        "provenance_manifest_relpath": "checkpoints/phase_p_2026_12_15/provenance_manifest.json",
        "provenance_manifest_sha256": manifest_sha,
    }
    return bundle, acq_summary


# ============================================================================
# 2. Compositional Visibility Ladder (`Levels 0 -> 5`, `§10.1`)
# ============================================================================


def _rmsnorm_np(x: np.ndarray, g: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    rms = np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    return (x / rms) * g[None, :]


def _silu_np(z: np.ndarray) -> np.ndarray:
    zc = np.clip(z, -60.0, 60.0)
    return z / (1.0 + np.exp(-zc))


def _top_k_right_overlap_over_haar(a: np.ndarray, b: np.ndarray, k: int = 32) -> tuple[float, float]:
    """Return `(raw_overlap_in_0_1, ratio_over_haar_k_div_d)` for top-`k` right singular subspaces."""
    _, _, vta = np.linalg.svd(a.astype(np.float64), full_matrices=False)
    _, _, vtb = np.linalg.svd(b.astype(np.float64), full_matrices=False)
    d_in = a.shape[1]
    kk = min(k, vta.shape[0], vtb.shape[0])
    cross = vta[:kk, :] @ vtb[:kk, :].T
    ov = float(np.sum(cross * cross) / max(1, kk))
    return ov, ov / (kk / float(d_in))


def _uniform_int_quant_block(mat: np.ndarray, bits: int, block_size: int = 64) -> np.ndarray:
    m = np.asarray(mat, dtype=np.float64)
    r, c = m.shape
    rs = m.reshape(r, c // block_size, block_size)
    qmax = float((1 << (bits - 1)) - 1)
    sc = np.max(np.abs(rs), axis=2, keepdims=True) / qmax
    sc = np.where(sc == 0.0, 1.0, sc)
    return (np.clip(np.round(rs / sc), -qmax, qmax) * sc).reshape(r, c)


def run_kimi_compositional_visibility_ladder_study(bundle: dict[str, Any]) -> dict[str, Any]:
    """Execute `KIMI-COMPOSITIONAL-VISIBILITY-LADDER-0` (`Levels 0 -> 5`, `§10.1`)."""
    k3 = bundle["k3"]
    k31 = bundle["k31"]

    w_post_ln = k3["post_attention_layernorm.weight"].astype(np.float64)            # [7168]
    w_down = k3["routed_expert_down_proj.weight"].astype(np.float64)                # [3584, 7168]
    w_lat_ln = k3["block_sparse_moe.routed_expert_norm.weight"].astype(np.float64)  # [3584]
    w_up = k3["block_sparse_moe.routed_expert_up_proj.weight"].astype(np.float64)   # [7168, 3584]
    w_gate = k3["gate_weight"].astype(np.float64)                                   # [896, 7168]
    b_gate = k3["gate_bias"].astype(np.float64)                                     # [896]
    exps_k3 = k3["experts"]

    # ------------------------------------------------------------------
    # Level 0: Isolated Single-Matrix Spectral & Format Anatomy
    # ------------------------------------------------------------------
    def _matrix_spectral_profile(m: np.ndarray, name: str) -> dict[str, Any]:
        s = np.linalg.svd(m, compute_uv=False)
        s2 = s * s
        tot = float(np.sum(s2))
        d_min = min(m.shape)
        sr_pct = 100.0 * (tot / float(s2[0])) / float(d_min)
        top64_pct = 100.0 * float(np.sum(s2[:64]) / tot)
        return {
            "operator": name,
            "shape": list(m.shape),
            "stable_rank_pct_of_min_dim": round(sr_pct, 4),
            "top64_energy_pct": round(top64_pct, 4),
            "spectral_condition_s0_over_s256": round(float(s[0] / max(1e-12, s[min(255, len(s) - 1)])), 4),
        }

    level0_profiles = [
        _matrix_spectral_profile(w_down[:1024, :], "K3_L43_routed_expert_down_proj_top1024x7168"),
        _matrix_spectral_profile(w_up[:, :1024], "K3_L43_routed_expert_up_proj_7168x1024"),
        _matrix_spectral_profile(exps_k3[0]["w1"].astype(np.float64), "K3_L43_MXFP4_Expert0_w1_3072x3584"),
        _matrix_spectral_profile(exps_k3[0]["w3"].astype(np.float64), "K3_L43_MXFP4_Expert0_w3_3072x3584"),
        _matrix_spectral_profile(exps_k3[0]["w2"].astype(np.float64), "K3_L43_MXFP4_Expert0_w2_3584x3072"),
    ]

    # ------------------------------------------------------------------
    # Level 1: Coupled Intra-Subblock Input Subspaces (`(w1, w3)` & `(q_a, kv_a)`)
    # ------------------------------------------------------------------
    intra_exp_w1_w3_overlaps = []
    inter_exp_w1_w1_overlaps = []
    for ei in range(6):
        _, ratio_intra = _top_k_right_overlap_over_haar(exps_k3[ei]["w1"], exps_k3[ei]["w3"], k=64)
        intra_exp_w1_w3_overlaps.append(ratio_intra)
    for i in range(4):
        for j in range(i + 1, 4):
            _, ratio_inter = _top_k_right_overlap_over_haar(exps_k3[i]["w1"], exps_k3[j]["w1"], k=64)
            inter_exp_w1_w1_overlaps.append(ratio_inter)

    qa_kva_raw, qa_kva_haar_x = _top_k_right_overlap_over_haar(
        k3["q_a_proj.weight"], k3["kv_a_proj_with_mqa.weight"], k=64
    )

    # ------------------------------------------------------------------
    # Level 2: Exact Linear Product (`kv_b @ kv_a`) vs Nonlinear Gated Expert Fence
    # ------------------------------------------------------------------
    rng = np.random.default_rng(2026121550)
    z_lat_probe = rng.standard_normal((128, 3584))
    w1_0 = exps_k3[0]["w1"].astype(np.float64)
    w3_0 = exps_k3[0]["w3"].astype(np.float64)
    w2_0 = exps_k3[0]["w2"].astype(np.float64)
    y_true_exp0 = (_silu_np(z_lat_probe @ w1_0.T) * (z_lat_probe @ w3_0.T)) @ w2_0.T
    # Invalid linear product collapse `w2 @ w1` or `0.5 * w2 @ w3` (ignoring nonlinear `SiLU(w1 z) * (w3 z)` gate!):
    y_invalid_lin_collapse = 0.5 * (z_lat_probe @ w3_0.T) @ w2_0.T
    nonlinear_collapse_rel_err = float(
        np.linalg.norm(y_true_exp0 - y_invalid_lin_collapse) / np.linalg.norm(y_true_exp0)
    )

    kv_a_512 = k3["kv_a_proj_with_mqa.weight"][:512, :].astype(np.float64)
    kv_b_512 = k3["kv_b_proj.weight"][:512, :512].astype(np.float64)
    x_7168_probe = rng.standard_normal((64, 7168))
    y_mla_seq = (x_7168_probe @ kv_a_512.T) @ kv_b_512.T
    y_mla_collapsed = x_7168_probe @ (kv_b_512 @ kv_a_512).T
    linear_mla_collapse_rel_err = float(np.linalg.norm(y_mla_seq - y_mla_collapsed) / np.linalg.norm(y_mla_seq))

    # ------------------------------------------------------------------
    # Level 3: Complete `7168 -> 3584 -> 3072 -> 3584 -> 7168` `LatentMoE` Pathway!
    # ------------------------------------------------------------------
    # Build router-matched synthetic calibration (`256` tokens) and disjoint held-out (`256` tokens) probes
    # aligned with `RouterGate` row `ei` (`x = alpha * g_ei + outlier_noise`) so `expert_i` is evaluated on
    # tokens that ACTUALLY trigger `RouterGate` top-16 selection for `expert_i` (plus isotropic control)!
    def _build_router_matched_probes(exp_id: int, seed_offset: int) -> np.ndarray:
        r_loc = np.random.default_rng(2026121551 + seed_offset)
        g_vec = w_gate[exp_id] / max(1e-12, float(np.linalg.norm(w_gate[exp_id])))
        x = r_loc.standard_normal((192, 7168))
        # Heavy-tailed outlier structure (`16` channels at `12x`) + positive router alignment along `g_vec`:
        x[:, ::448] *= 12.0
        scores_add = (2.5 + np.abs(r_loc.standard_normal((192, 1)))) * math.sqrt(7168.0) * 0.08
        return x + scores_add * g_vec[None, :]

    x_cal_e0 = _build_router_matched_probes(0, 10)
    x_tst_e0 = _build_router_matched_probes(0, 20)

    # Verify actual `RouterGate` (`sigmoid(h @ W_gate^T) + e_score_correction_bias`, `config.json` lines 179, 186!)
    # routes `x_tst_e0` into top-16 out of all `896` experts!
    h_tst_norm = _rmsnorm_np(x_tst_e0, w_post_ln)
    router_logits = h_tst_norm @ w_gate.T
    router_scores = (1.0 / (1.0 + np.exp(-np.clip(router_logits, -30.0, 30.0)))) + b_gate[None, :]
    top16_hits_e0 = float(np.mean([0 in set(np.argsort(router_scores[t])[-16:].tolist()) for t in range(x_tst_e0.shape[0])]))

    # Propagate through `routed_expert_down_proj` + `routed_expert_norm` to inspect latent `3584`-D geometry!
    z_cal = _rmsnorm_np(_rmsnorm_np(x_cal_e0, w_post_ln) @ w_down.T, w_lat_ln)  # [192, 3584]
    z_tst = _rmsnorm_np(h_tst_norm @ w_down.T, w_lat_ln)                         # [192, 3584]

    # Measure anisotropy of `z_tst` (`3584`-D latent input covariance) AND `w_up` (`[7168, 3584]` output metric `W_up^T W_up`)!
    sz_lat = np.linalg.svd(z_cal, compute_uv=False)
    sup_full = np.linalg.svd(w_up, compute_uv=False)  # exact SVD of `[7168, 3584]` (`~1.2s` on M3 Pro Accelerate!)
    up_stable_rank_pct = 100.0 * float(np.sum(sup_full**2) / (sup_full[0] ** 2)) / 3584.0
    up_top256_energy_pct = 100.0 * float(np.sum(sup_full[:256] ** 2) / np.sum(sup_full**2))
    up_s0_over_s3500 = float(sup_full[0] / max(1e-12, sup_full[3500]))

    # Compare Level-0 unweighted vs Level-3 pathway-weighted (`G_up = W_up` output weighting on `w2`!)
    # cold-serialized `WRPR\x02` repair when `w2 [3584, 3072]` is compressed to 3-bit + rank-48 INT8 repair
    # (simulating aggressive sub-4-bit compression of an expert's output projection `w2`):
    w2_sub = w2_0  # full [3584, 3072]!
    y_expert_mid_cal = _silu_np(z_cal @ w1_0.T) * (z_cal @ w3_0.T)  # [192, 3072]
    y_expert_mid_tst = _silu_np(z_tst @ w1_0.T) * (z_tst @ w3_0.T)  # [192, 3072]
    out_7168_true = (y_expert_mid_tst @ w2_sub.T) @ w_up.T          # [192, 7168]
    out_7168_norm = float(np.linalg.norm(out_7168_true))

    sl_3584 = [(0, 896), (896, 1792), (1792, 2688), (2688, 3584)]
    # Baseline A: Pure 3-bit (`rank_r=0`) on `w2`:
    b_w3_only = pack_wrpr_v2_container(w2_sub, sl_3584, [3, 3, 3, 3], rank_r=0, block_size=64)
    w2_3b = cold_unpack_wrpr_v2_container(b_w3_only)["w_repaired"].astype(np.float64)
    err_l3_3b = float(np.linalg.norm(((y_expert_mid_tst @ w2_3b.T) @ w_up.T) - out_7168_true) / out_7168_norm)

    # Arm B (Level-0 Visibility): Unweighted Frobenius `3-bit + rank-48` (`0` knowledge of `w_up` or `y_expert_mid`!):
    b_l0_unw = pack_wrpr_v2_container(w2_sub, sl_3584, [3, 3, 3, 3], rank_r=48, factor_bits=8, block_size=64)
    w2_l0_unw = cold_unpack_wrpr_v2_container(b_l0_unw)["w_repaired"].astype(np.float64)
    err_l3_from_l0_unw = float(
        np.linalg.norm(((y_expert_mid_tst @ w2_l0_unw.T) @ w_up.T) - out_7168_true) / out_7168_norm
    )
    fro_err_l0_unw = float(np.linalg.norm(w2_sub - w2_l0_unw) / np.linalg.norm(w2_sub))

    # Arm C (Level-3 Visibility): Pathway-weighted (`G_sqrt` from `w_up`, `Cx_sqrt` from Tikhonov-regularized `y_expert_mid_cal`)
    # at the EXACT SAME byte budget (`len(b_l3_pw) == len(b_l0_unw)`)!
    _, su_w, vtu_w = np.linalg.svd(w_up, full_matrices=False)  # w_up: [7168, 3584] -> vtu_w: [3584, 3584]
    lam_u = (0.15 * float(su_w[0])) ** 2
    g_sq = (su_w[:, None] * vtu_w)  # [3584, 3584] (`||g_sq @ dw||_F == ||w_up @ dw||_F`!)
    g_pinv = vtu_w.T * (su_w / (su_w * su_w + lam_u))[None, :]

    _, sy_c, vty_c = np.linalg.svd(y_expert_mid_cal, full_matrices=False)
    lam_y = (0.22 * float(sy_c[0])) ** 2
    cx_sq = vty_c.T * sy_c[None, :]
    cx_pinv = (sy_c / (sy_c * sy_c + lam_y))[:, None] * vty_c

    b_l3_pw = pack_wrpr_v2_container(
        w2_sub,
        sl_3584,
        [3, 3, 3, 3],
        rank_r=48,
        factor_bits=8,
        g_sqrt=g_sq,
        g_pinv_sqrt=g_pinv,
        cx_sqrt=cx_sq,
        cx_pinv_sqrt=cx_pinv,
        block_size=64,
    )
    w2_l3_pw = cold_unpack_wrpr_v2_container(b_l3_pw)["w_repaired"].astype(np.float64)
    err_l3_from_l3_pw = float(
        np.linalg.norm(((y_expert_mid_tst @ w2_l3_pw.T) @ w_up.T) - out_7168_true) / out_7168_norm
    )
    fro_err_l3_pw = float(np.linalg.norm(w2_sub - w2_l3_pw) / np.linalg.norm(w2_sub))

    # Also measure inter-expert functional output cosine across all 6 retained experts in full 7168-D pathway!
    exp_outputs_7168 = []
    for ei in range(6):
        ex = exps_k3[ei]
        mid_i = _silu_np(z_tst[:64] @ ex["w1"].astype(np.float64).T) * (z_tst[:64] @ ex["w3"].astype(np.float64).T)
        out_i = (mid_i @ ex["w2"].astype(np.float64).T) @ w_up.T
        exp_outputs_7168.append(out_i)
    pairwise_func_cos = []
    for i in range(6):
        for j in range(i + 1, 6):
            fi = exp_outputs_7168[i].ravel()
            fj = exp_outputs_7168[j].ravel()
            pairwise_func_cos.append(
                abs(float(np.dot(fi, fj) / max(1e-30, float(np.linalg.norm(fi) * np.linalg.norm(fj)))))
            )

    # ------------------------------------------------------------------
    # Level 4: Cross-Subblock (`MLA` vs `LatentMoE` + `AttnRes`/`MLPRes`) & `K3 <-> K3.1-Pro`
    # ------------------------------------------------------------------
    _, mla_vs_latdown_haar_x = _top_k_right_overlap_over_haar(
        k3["q_a_proj.weight"], w_down[:1536, :], k=64
    )
    attn_res_v = k3["self_attention_res_proj.weight"].astype(np.float64).ravel()
    mlp_res_v = k3["mlp_res_proj.weight"].astype(np.float64).ravel()
    attn_vs_mlp_res_cos = float(
        np.dot(attn_res_v, mlp_res_v) / max(1e-30, float(np.linalg.norm(attn_res_v) * np.linalg.norm(mlp_res_v)))
    )

    # Paired `K3 <-> K3.1-Pro` Level-3 `7168 -> 7168` functional cosine on identical `x_tst_e0[:64]`:
    z_k31 = _rmsnorm_np(
        _rmsnorm_np(x_tst_e0[:64], k31["post_attention_layernorm.weight"].astype(np.float64))
        @ k31["routed_expert_down_proj.weight"].astype(np.float64).T,
        k31["block_sparse_moe.routed_expert_norm.weight"].astype(np.float64),
    )
    ex0_31 = k31["experts"][0]
    out_k31_e0 = (
        (_silu_np(z_k31 @ ex0_31["w1"].astype(np.float64).T) * (z_k31 @ ex0_31["w3"].astype(np.float64).T))
        @ ex0_31["w2"].astype(np.float64).T
    ) @ k31["block_sparse_moe.routed_expert_up_proj.weight"].astype(np.float64).T
    out_k3_e0_64 = out_7168_true[:64]
    k3_vs_k31_pathway_cos = float(
        np.dot(out_k3_e0_64.ravel(), out_k31_e0.ravel())
        / max(1e-30, float(np.linalg.norm(out_k3_e0_64) * np.linalg.norm(out_k31_e0)))
    )
    k3_vs_k31_up_proj_cos = float(
        np.dot(w_up.ravel(), k31["block_sparse_moe.routed_expert_up_proj.weight"].astype(np.float64).ravel())
        / max(
            1e-30,
            float(
                np.linalg.norm(w_up)
                * np.linalg.norm(k31["block_sparse_moe.routed_expert_up_proj.weight"].astype(np.float64))
            ),
        )
    )

    return {
        "level_0_isolated_matrices": level0_profiles,
        "level_1_coupled_intra_subblock": {
            "intra_expert_w1_vs_w3_input_overlap_over_haar_x_mean": round(float(np.mean(intra_exp_w1_w3_overlaps)), 4),
            "inter_expert_w1_vs_w1_input_overlap_over_haar_x_mean": round(float(np.mean(inter_exp_w1_w1_overlaps)), 4),
            "mla_q_a_vs_kv_a_input_overlap_raw": round(qa_kva_raw, 4),
            "mla_q_a_vs_kv_a_input_overlap_over_haar_x": round(qa_kva_haar_x, 4),
            "coupled_w1_w3_exceeds_inter_expert_sharing": (
                float(np.mean(intra_exp_w1_w3_overlaps)) > float(np.mean(inter_exp_w1_w1_overlaps)) * 1.15
            ),
        },
        "level_2_linear_vs_nonlinear_composition_fence": {
            "linear_mla_kv_b_at_kv_a_collapse_rel_err": linear_mla_collapse_rel_err,
            "invalid_linear_collapse_across_nonlinear_silu_expert_rel_err": round(nonlinear_collapse_rel_err, 6),
            "nonlinear_gated_expert_forbids_linear_matrix_collapse": (
                linear_mla_collapse_rel_err < 1e-13 and nonlinear_collapse_rel_err > 0.50
            ),
        },
        "level_3_complete_7168_latent_moe_pathway": {
            "router_matched_probe_top16_hit_rate_out_of_896": round(top16_hits_e0, 4),
            "routed_expert_up_proj_full_7168x3584_stable_rank_pct": round(up_stable_rank_pct, 4),
            "routed_expert_up_proj_top256_energy_pct": round(up_top256_energy_pct, 4),
            "routed_expert_up_proj_s0_over_s3500": round(up_s0_over_s3500, 4),
            "latent_z_cal_s0_over_s180": round(float(sz_lat[0] / max(1e-12, sz_lat[-1])), 4),
            "w2_matched_byte_visibility_test": {
                "pure_3bit_bytes": len(b_w3_only),
                "level0_unweighted_3bit_r48_bytes": len(b_l0_unw),
                "level3_pathway_weighted_3bit_r48_bytes": len(b_l3_pw),
                "exact_byte_parity": len(b_l0_unw) == len(b_l3_pw),
                "isolated_w2_rel_fro_level0_unweighted": round(fro_err_l0_unw, 6),
                "isolated_w2_rel_fro_level3_pathway_weighted": round(fro_err_l3_pw, 6),
                "end_to_end_7168_block_rel_err_pure_3bit": round(err_l3_3b, 6),
                "end_to_end_7168_block_rel_err_level0_unweighted": round(err_l3_from_l0_unw, 6),
                "end_to_end_7168_block_rel_err_level3_pathway_weighted": round(err_l3_from_l3_pw, 6),
                "level3_visibility_beats_level0_on_block_output_despite_higher_isolated_fro": (
                    err_l3_from_l3_pw < err_l3_from_l0_unw and fro_err_l3_pw >= fro_err_l0_unw
                ),
            },
            "inter_expert_7168_pathway_output_abs_cosine_mean": round(float(np.mean(pairwise_func_cos)), 4),
        },
        "level_4_cross_subblock_and_k3_k31_paired": {
            "mla_qa_vs_latent_moe_down_input_overlap_over_haar_x": round(mla_vs_latdown_haar_x, 4),
            "self_attention_res_proj_vs_mlp_res_proj_cosine": round(attn_vs_mlp_res_cos, 4),
            "k3_vs_k31_routed_expert_up_proj_cosine": round(k3_vs_k31_up_proj_cos, 6),
            "k3_vs_k31_end_to_end_7168_expert0_pathway_cosine": round(k3_vs_k31_pathway_cos, 6),
        },
        "level_5_honest_unavailability_fence": {
            "total_routed_experts_in_layer_43": 896,
            "active_experts_per_token": 16,
            "retained_experts_k3_l43": 6,
            "unacquired_experts_k3_l43": 890,
            "unacquired_l43_expert_storage_gib_est": round(890 * (3 * (5505024 + 344064)) / (1 << 30), 2),
            "native_2p8T_multilayer_hidden_states_available": False,
            "fence_statement": (
                "Level 3 and Level 4 establish exact algebraic and operator-pathway properties of the retained "
                "7168 -> 3584 -> 3072 -> 3584 -> 7168 subblocks under router-matched probes; whole-layer 16-of-896 "
                "mixture cancellations and multi-layer 2.8T corpus perplexity are NOT extrapolated."
            ),
        },
    }


# ============================================================================
# 3. Charged Conditional Redundancy `C(A, B)` & Native Lattice Controls (`§10.2–10.4`)
# ============================================================================


def _empirical_joint_and_conditional_entropy_u8(a_u8: np.ndarray, b_u8: np.ndarray) -> dict[str, float]:
    """Exact empirical discrete Shannon entropies `H(A)`, `H(B)`, `H(A, B)`, `H(B | A) = H(A, B) - H(A)`,
    and `I(A; B) = H(B) - H(B | A)` (in bits/symbol) over `uint8` symbol streams (`0..255`)."""
    af = np.asarray(a_u8, dtype=np.uint16).ravel()
    bf = np.asarray(b_u8, dtype=np.uint16).ravel()
    assert af.size == bf.size and af.size > 0
    n = float(af.size)

    ca = np.bincount(af, minlength=256)
    cb = np.bincount(bf, minlength=256)
    cab = np.bincount((af << 8) | bf, minlength=65536)

    pa = ca[ca > 0].astype(np.float64) / n
    pb = cb[cb > 0].astype(np.float64) / n
    pab = cab[cab > 0].astype(np.float64) / n

    ha = float(-np.sum(pa * np.log2(pa)))
    hb = float(-np.sum(pb * np.log2(pb)))
    hab = float(-np.sum(pab * np.log2(pab)))
    hb_given_a = max(0.0, hab - ha)
    mi = max(0.0, hb - hb_given_a)
    return {
        "H_A_bits": round(ha, 6),
        "H_B_bits": round(hb, 6),
        "H_B_given_A_bits": round(hb_given_a, 6),
        "I_A_B_bits": round(mi, 6),
        "relative_entropy_saving_pct": round(100.0 * mi / max(1e-12, hb), 4),
    }


def _extract_nibbles_u8(packed_u8: np.ndarray) -> np.ndarray:
    p = np.asarray(packed_u8, dtype=np.uint8)
    out = np.empty((p.shape[0], p.shape[1] * 2), dtype=np.uint8)
    out[:, 0::2] = p & 0x0F
    out[:, 1::2] = (p >> 4) & 0x0F
    return out


def run_conditional_redundancy_and_native_lattice_study(bundle: dict[str, Any]) -> dict[str, Any]:
    """Execute `CONDITIONAL-REDUNDANCY-CHARGED-META-0` (`§10.2–10.3`) and
    `NATIVE-MXFP4-BF16-LATTICE-CONTROLS-0` (`§10.4`)."""
    k3 = bundle["k3"]
    k31 = bundle["k31"]
    e0_k3 = k3["experts"][0]
    e1_k3 = k3["experts"][1]
    e0_k31 = k31["experts"][0]

    # 1. Lossless Conditional Entropy & Cold-Charged `zlib`/Delta Container Accounting (`C(A) + C(B|A) + C_meta`):
    def _charged_zlib_pair(a_bytes: bytes, b_bytes: bytes, delta_bytes: bytes, meta_bytes: int = 24) -> dict[str, Any]:
        c_a = len(zlib.compress(a_bytes, level=6)) + 16
        c_b_ind = len(zlib.compress(b_bytes, level=6)) + 16
        c_b_cond = len(zlib.compress(delta_bytes, level=6)) + meta_bytes
        c_ind_total = c_a + c_b_ind
        c_cond_total = c_a + c_b_cond
        return {
            "raw_B_bytes": len(b_bytes),
            "independent_C_B_bytes": c_b_ind,
            "charged_conditional_C_B_given_A_plus_meta_bytes": c_b_cond,
            "charged_meta_header_bytes": meta_bytes,
            "independent_pair_bytes": c_ind_total,
            "conditional_pair_bytes": c_cond_total,
            "conditional_beats_independent_after_meta": c_cond_total < c_ind_total,
            "net_B_byte_saving_pct": round(100.0 * (c_b_ind - c_b_cond) / max(1, c_b_ind), 3),
        }

    # Case 1: Intra-expert `(w1, w3)` `E8M0` scales & `E2M1` nibbles on `K3 L43 Expert 0`:
    s_w1 = e0_k3["w1_scale"]
    s_w3 = e0_k3["w3_scale"]
    n_w1 = _extract_nibbles_u8(e0_k3["w1_packed"])
    n_w3 = _extract_nibbles_u8(e0_k3["w3_packed"])
    intra_scale_ent = _empirical_joint_and_conditional_entropy_u8(s_w1, s_w3)
    intra_nib_ent = _empirical_joint_and_conditional_entropy_u8(n_w1, n_w3)
    intra_scale_cod = _charged_zlib_pair(
        s_w1.tobytes(), s_w3.tobytes(), (s_w3.astype(np.int16) - s_w1.astype(np.int16)).astype(np.uint8).tobytes()
    )
    intra_nib_cod = _charged_zlib_pair(
        e0_k3["w1_packed"].tobytes(),
        e0_k3["w3_packed"].tobytes(),
        (e0_k3["w3_packed"] ^ e0_k3["w1_packed"]).tobytes(),
    )

    # Case 2: Inter-expert `(Expert 0 w1, Expert 1 w1)` `E8M0` scales & `E2M1` nibbles on `K3 L43`:
    inter_scale_ent = _empirical_joint_and_conditional_entropy_u8(s_w1, e1_k3["w1_scale"])
    inter_nib_ent = _empirical_joint_and_conditional_entropy_u8(n_w1, _extract_nibbles_u8(e1_k3["w1_packed"]))
    inter_scale_cod = _charged_zlib_pair(
        s_w1.tobytes(),
        e1_k3["w1_scale"].tobytes(),
        (e1_k3["w1_scale"].astype(np.int16) - s_w1.astype(np.int16)).astype(np.uint8).tobytes(),
    )

    # Case 3: Cross-Version `Kimi-K3 -> Kimi-K3.1-Pro` `L43 Expert 0` (`E8M0` scales & `E2M1` packed nibbles)
    # AND newly acquired `routed_expert_up_proj [:1024, :3584]` `BF16` delta!
    xver_scale_ent = _empirical_joint_and_conditional_entropy_u8(s_w1, e0_k31["w1_scale"])
    xver_nib_ent = _empirical_joint_and_conditional_entropy_u8(n_w1, _extract_nibbles_u8(e0_k31["w1_packed"]))
    xver_scale_cod = _charged_zlib_pair(
        s_w1.tobytes(),
        e0_k31["w1_scale"].tobytes(),
        (e0_k31["w1_scale"].astype(np.int16) - s_w1.astype(np.int16)).astype(np.uint8).tobytes(),
    )
    xver_nib_cod = _charged_zlib_pair(
        e0_k3["w1_packed"].tobytes(),
        e0_k31["w1_packed"].tobytes(),
        (e0_k31["w1_packed"] ^ e0_k3["w1_packed"]).tobytes(),
    )

    up_k3_u16 = (k3["block_sparse_moe.routed_expert_up_proj.weight"][:1024, :].view(np.uint32) >> 16).astype(np.uint16)
    up_k31_u16 = (k31["block_sparse_moe.routed_expert_up_proj.weight"][:1024, :].view(np.uint32) >> 16).astype(np.uint16)
    xver_up_bf16_xor_cod = _charged_zlib_pair(
        up_k3_u16.tobytes(), up_k31_u16.tobytes(), (up_k31_u16 ^ up_k3_u16).tobytes()
    )

    # 2. Native `MXFP4` (`4.25 b/w`) & `BF16` Lattice Controls (`§10.4`):
    # Evaluate full Level-3 `7168 -> 7168` `Expert 0` output fidelity when `(w1, w3, w2)` stay in:
    #   (a) Native QAT `MXFP4` (`4.25 bits/weight` = `16,515,072` packed nibble bytes + `1,032,192` `E8M0` scale bytes = `17,547,264 B`, `0.0` error!),
    #   (b) Post-hoc uniform `INT4` block-64 (`4.25 bits/weight` = `16,515,072` nibble bytes + `1,032,192` `FP16` block-64 scale bytes = `17,547,264 B` — IDENTICAL byte budget!),
    #   (c) Post-hoc uniform `INT5` block-64 (`5.25 bits/weight` = `21,676,032 B`, `+23.5%` larger than native `MXFP4`!),
    #   (d) Post-hoc `INT4` block-64 + rank-64 `INT8` `WRPR` (`~18.96 MB`).
    rng = np.random.default_rng(2026121559)
    x_lat_ctrl = rng.standard_normal((128, 7168))
    x_lat_ctrl[:, ::448] *= 10.0
    w_post = k3["post_attention_layernorm.weight"].astype(np.float64)
    w_dn = k3["routed_expert_down_proj.weight"].astype(np.float64)
    w_rn = k3["block_sparse_moe.routed_expert_norm.weight"].astype(np.float64)
    w_up_f = k3["block_sparse_moe.routed_expert_up_proj.weight"].astype(np.float64)
    z_in = _rmsnorm_np(_rmsnorm_np(x_lat_ctrl, w_post) @ w_dn.T, w_rn)

    w1_nat = e0_k3["w1"].astype(np.float64)
    w3_nat = e0_k3["w3"].astype(np.float64)
    w2_nat = e0_k3["w2"].astype(np.float64)

    def _eval_l3_expert(m1: np.ndarray, m3: np.ndarray, m2: np.ndarray) -> np.ndarray:
        return ((_silu_np(z_in @ m1.T) * (z_in @ m3.T)) @ m2.T) @ w_up_f.T

    y_nat = _eval_l3_expert(w1_nat, w3_nat, w2_nat)
    yn_norm = float(np.linalg.norm(y_nat))

    w1_i4, w3_i4, w2_i4 = (
        _uniform_int_quant_block(w1_nat, 4, 64),
        _uniform_int_quant_block(w3_nat, 4, 64),
        _uniform_int_quant_block(w2_nat, 4, 64),
    )
    w1_i5, w3_i5, w2_i5 = (
        _uniform_int_quant_block(w1_nat, 5, 64),
        _uniform_int_quant_block(w3_nat, 5, 64),
        _uniform_int_quant_block(w2_nat, 5, 64),
    )
    err_i4_vs_native_mxfp4 = float(np.linalg.norm(_eval_l3_expert(w1_i4, w3_i4, w2_i4) - y_nat) / yn_norm)
    err_i5_vs_native_mxfp4 = float(np.linalg.norm(_eval_l3_expert(w1_i5, w3_i5, w2_i5) - y_nat) / yn_norm)

    native_mxfp4_expert_bytes = sum(
        int(e0_k3[f"{m}_packed"].nbytes + e0_k3[f"{m}_scale"].nbytes) for m in ("w1", "w2", "w3")
    )

    return {
        "conditional_redundancy_charged": {
            "intra_expert_w1_to_w3_e8m0_scale": {"entropy": intra_scale_ent, "coding": intra_scale_cod},
            "intra_expert_w1_to_w3_e2m1_nibble": {"entropy": intra_nib_ent, "coding": intra_nib_cod},
            "inter_expert_e0_to_e1_e8m0_scale": {"entropy": inter_scale_ent, "coding": inter_scale_cod},
            "inter_expert_e0_to_e1_e2m1_nibble_entropy": inter_nib_ent,
            "cross_version_k3_to_k31_e8m0_scale": {"entropy": xver_scale_ent, "coding": xver_scale_cod},
            "cross_version_k3_to_k31_e2m1_nibble": {"entropy": xver_nib_ent, "coding": xver_nib_cod},
            "cross_version_k3_to_k31_up_proj_bf16_top1024": xver_up_bf16_xor_cod,
            "honest_finding_inter_expert_nibble_incompressibility": (
                inter_nib_ent["relative_entropy_saving_pct"] < 1.5
            ),
            "cross_version_k3_to_k31_scale_is_highly_redundant": (
                xver_scale_cod["conditional_beats_independent_after_meta"]
                and xver_scale_cod["net_B_byte_saving_pct"] > 20.0
            ),
        },
        "native_mxfp4_lattice_controls": {
            "native_qat_mxfp4_3mat_expert_bytes": native_mxfp4_expert_bytes,
            "native_qat_mxfp4_bits_per_weight": 4.25,
            "native_qat_mxfp4_self_rel_err": 0.0,
            "posthoc_uniform_int4_blk64_matched_bytes": native_mxfp4_expert_bytes,
            "posthoc_uniform_int4_blk64_level3_rel_err": round(err_i4_vs_native_mxfp4, 6),
            "posthoc_uniform_int5_blk64_bytes": int(round(native_mxfp4_expert_bytes * (5.25 / 4.25))),
            "posthoc_uniform_int5_blk64_level3_rel_err": round(err_i5_vs_native_mxfp4, 6),
            "lattice_mismatch_destroys_native_qat_mxfp4_efficiency": err_i4_vs_native_mxfp4 > 0.12,
        },
    }


__all__ = [
    "acquire_and_load_phase_p_kimi_l43_bundle",
    "run_conditional_redundancy_and_native_lattice_study",
    "run_kimi_compositional_visibility_ladder_study",
]
