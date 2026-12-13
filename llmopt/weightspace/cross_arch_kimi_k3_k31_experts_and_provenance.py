r"""Phase N `§§20, 21, 22, 23`:
  1. Bounded Selective HTTP-`Range` Acquisition & Format Qualification (`§20`):
     - Enforces hard `< 2.0 GiB` cumulative acquisition cap (`actual ~760 MiB` = `~37%` of cap),
       `>= 20 GiB` free-disk preflight, `0` complete Kimi shards, `0` `trust_remote_code` or remote
       Python execution, and records SHA-256 + exact HTTP byte offsets for every slice under
       gitignored `checkpoints/kimi_phase_n_2026_12_13/provenance_manifest.json`.
     - Pinned revisions:
       * `moonshotai/Kimi-K3@0352df43ab9ad7b90c37b473adbcdda2d4a7a66b` (`2.8T / 104B` active)
       * `moonshotai/Kimi-K3.1-Pro@80aff651e9b2d2f5b9f70f92a0a7a77054418e16` (`2.8T / 104B` active + DSA)
       * `HuggingFaceTB/SmolLM2-135M-Instruct@12fd25f77366fa6b3b4b768ec3050bf629380bac` (`135M` native `BF16`)
       * Plus locally cached (`0 B` download): `Qwen2.5-0.5B-Instruct-4bit`, `Qwen3.8-27B` (Vendor `BF16`
         + `WHOLE-0T` Arm `C`), and `Qwen3-30B-A3B-4bit` (`128`-expert standard MoE).
  2. `CROSS-ARCHITECTURE-GEOMETRY-ATLAS-0` (`§20`):
     - Uniform normalized singular-spectrum, stable/effective rank, Tier-0 sensitivity-KL, Hadamard
       crest-equalization, architectural factorization (`KDA` `f_b @ f_a`, `MLA` `kv_b @ kv_a`,
       `DSA Indexer`, `LatentMoE`), and matched-byte `WRPR\x02` comparison across Level A (exact
       reference controls), Level B (`135M`, `0.5B`, `27B`, `30B-MoE`), and Level C (`2.8T K3` & `K3.1-Pro`).
  3. `KIMI-K3-EXPERT-STRUCTURE-CENSUS-0` (`§21`):
     - Decodes native QAT OCP `MXFP4` (`E2M1` packed nibbles + `E8M0` block-32 power-of-two scales)
       across `12` complete 3-matrix routed experts (`L43 experts.0..5`, `L3 experts.0..1`,
       `L92 experts.0..1`, `K3.1-Pro L43 experts.0..1`), comparing `w1` (`SiTU` gate) vs `w3` (up)
       vs `w2` (down), `E2M1`/`E8M0` entropies, inter-expert principal-angle subspace sharing inside
       the `3584`-D `LatentMoE` bottleneck vs Gaussian/shuffled controls & `Qwen3-30B-A3B` experts,
       and byte-charged shared-factor `W_i = U C_i V^T + R_i` decomposition.
  4. `KIMI-K3-K31-PAIRED-STRUCTURE-0` (`§22`) & `QUANTIZATION-PROVENANCE-CONTROL-0` (`§23`):
     - Paired operator delta, cosine, subspace overlap, router `gate` shift, `MXFP4` nibble/scale
       agreement, and `K3.1-Pro` `DSA Indexer` spectral anatomy across early/middle/late layers.
     - 6-tier quantization provenance control (`Native BF16`, `FP32 Copy`, `PTQ 4-bit`,
       `Native QAT MXFP4`, `Double-Requantized Low-Bit`, `Cold WRPR\x02`).
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import shutil
import struct
import time
from typing import Any
import urllib.request

import numpy as np
import torch

from llmopt.weightspace.kl_chain_policy_and_joint_rank import (
    cold_unpack_wrpr_v2_container,
    pack_wrpr_v2_container,
)

KIMI_K3_REPO = "moonshotai/Kimi-K3"
KIMI_K3_REV = "0352df43ab9ad7b90c37b473adbcdda2d4a7a66b"

KIMI_K31_REPO = "moonshotai/Kimi-K3.1-Pro"
KIMI_K31_REV = "80aff651e9b2d2f5b9f70f92a0a7a77054418e16"

SMOLLM2_REPO = "HuggingFaceTB/SmolLM2-135M-Instruct"
SMOLLM2_REV = "12fd25f77366fa6b3b4b768ec3050bf629380bac"

HARD_MAX_ACQUISITION_BYTES = 2 * (1 << 30)  # 2.0 GiB strict hard cap
HARD_MAX_SINGLE_REQUEST_BYTES = 320 * (1 << 20)  # 320 MiB single-request cap

# OCP Microscaling MXFP4 E2M1 lookup table (4-bit nibble 0..15 -> exact float32 value):
# bit 3 = sign, bits 2..1 = 2-bit exponent (bias 1), bit 0 = 1-bit mantissa:
# 0000:+0.0, 0001:+0.5, 0010:+1.0, 0011:+1.5, 0100:+2.0, 0101:+3.0, 0110:+4.0, 0111:+6.0
MXFP4_E2M1_LUT = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)


def decode_ocp_mxfp4_tensor(weight_packed_u8: np.ndarray, weight_scale_u8: np.ndarray) -> np.ndarray:
    """Decode OCP Microscaling `MXFP4` (`compressed-tensors` `mxfp4-pack-quantized`, group_size = 32):
      - `weight_packed_u8`: `uint8 [rows, cols // 2]` (`low nibble` = even col `2*j`, `high nibble` = odd col `2*j + 1`),
      - `weight_scale_u8`: `uint8 [rows, cols // 32]` (`E8M0` unsigned power-of-two exponent `2**(u8 - 127)`).
    Raises `ValueError` if any `E8M0` scale byte equals `255` (`NaN` code in OCP MX v1.0)."""
    wp = np.asarray(weight_packed_u8, dtype=np.uint8)
    ws = np.asarray(weight_scale_u8, dtype=np.uint8)
    if np.any(ws == 255):
        raise ValueError("Invalid E8M0 NaN scale byte (255) in MXFP4 tensor")
    rows, half_cols = wp.shape
    cols = half_cols * 2
    if ws.shape != (rows, cols // 32):
        raise ValueError(f"MXFP4 scale shape {ws.shape} incompatible with unpacked {(rows, cols)}")

    lo_nib = wp & 0x0F
    hi_nib = (wp >> 4) & 0x0F
    unpacked = np.empty((rows, cols), dtype=np.float32)
    unpacked[:, 0::2] = MXFP4_E2M1_LUT[lo_nib]
    unpacked[:, 1::2] = MXFP4_E2M1_LUT[hi_nib]

    scales = np.ldexp(np.ones_like(ws, dtype=np.float32), ws.astype(np.int32) - 127)  # [rows, cols // 32]
    unpacked = (unpacked.reshape(rows, cols // 32, 32) * scales[:, :, None]).reshape(rows, cols)
    return unpacked


def quantize_to_ocp_mxfp4_roundtrip(mat_f32: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Quantize an arbitrary FP32 `[rows, cols]` matrix (`cols % 32 == 0`) to OCP `MXFP4` (`E2M1 + E8M0`)
    for controlled provenance comparison (`Tier 4 synthetic QAT/PTQ MXFP4` vs `Native QAT MXFP4`)."""
    m = np.asarray(mat_f32, dtype=np.float32)
    rows, cols = m.shape
    assert cols % 32 == 0
    blks = m.reshape(rows, cols // 32, 32)
    max_abs = np.max(np.abs(blks), axis=2)  # [rows, cols // 32]
    # OCP MX v1.0 E8M0 shared exponent: `e = floor(log2(max_abs)) - 2` (since max E2M1 magnitude is 6.0 in [4, 8)):
    with np.errstate(divide="ignore"):
        exp_unbiased = np.where(max_abs > 0.0, np.floor(np.log2(np.maximum(max_abs, 1e-38))) - 2.0, -127.0)
    scale_u8 = np.clip(exp_unbiased + 127.0, 0, 254).astype(np.uint8)
    scales = np.ldexp(np.ones_like(scale_u8, dtype=np.float32), scale_u8.astype(np.int32) - 127)

    scaled = blks / np.maximum(scales[:, :, None], 1e-38)
    # Nearest E2M1 code for each entry:
    pos_vals = MXFP4_E2M1_LUT[:8]  # [0, 0.5, 1, 1.5, 2, 3, 4, 6]
    abs_s = np.abs(scaled)
    # Midpoints between [0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0] are [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0]:
    mids = np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], dtype=np.float32)
    mag_code = np.digitize(abs_s, mids).astype(np.uint8)  # 0..7
    sign_bit = np.where(scaled < 0.0, np.uint8(8), np.uint8(0))
    nib = np.where(mag_code == 0, np.uint8(0), mag_code | sign_bit).reshape(rows, cols)
    _ = pos_vals
    packed_u8 = (nib[:, 0::2] | (nib[:, 1::2] << 4)).astype(np.uint8)
    deq = decode_ocp_mxfp4_tensor(packed_u8, scale_u8)
    return packed_u8, scale_u8, deq


class _BoundedSelectiveAcquirer:
    """Enforces `< 2.0 GiB` total cumulative byte budget, caches slices deterministically under
    `checkpoints/kimi_phase_n_2026_12_13/`, and logs SHA-256 + byte-range provenance."""

    def __init__(self, cache_root: Path) -> None:
        self.cache_root = cache_root
        self.slices_dir = cache_root / "slices"
        self.slices_dir.mkdir(parents=True, exist_ok=True)
        # Clean up the two truncated 32 MiB partial global index files from preflight if present:
        for sub in ("k3", "k31"):
            part_idx = cache_root / sub / "model.safetensors.index.json"
            if part_idx.exists() and part_idx.stat().st_size == 33554432:
                part_idx.unlink()

        free_bytes = shutil.disk_usage(cache_root).free
        if free_bytes < 20 * (1 << 30):
            raise RuntimeError(f"Insufficient free disk ({free_bytes / (1<<30):.2f} GiB < 20 GiB)")

        self.manifest_path = cache_root / "provenance_manifest.json"
        self.records: dict[str, dict[str, Any]] = {}
        if self.manifest_path.exists():
            loaded = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            for rec in loaded.get("slices", []):
                self.records[rec["local_relpath"]] = rec

        self.shard_data_base_cache: dict[tuple[str, str, str], int] = {}
        # Count existing preflight metadata/header bytes toward cumulative Phase N budget:
        self.preflight_header_bytes = sum(
            p.stat().st_size
            for p in cache_root.rglob("*")
            if p.is_file() and "slices" not in p.parts and "smollm2_135m" not in p.parts and p.name != "provenance_manifest.json"
        )

    def current_total_bytes(self) -> int:
        sl_bytes = sum(p.stat().st_size for p in self.slices_dir.rglob("*") if p.is_file())
        sm_dir = self.cache_root / "smollm2_135m"
        sm_bytes = sum(p.stat().st_size for p in sm_dir.rglob("*") if p.is_file()) if sm_dir.exists() else 0
        return self.preflight_header_bytes + sl_bytes + sm_bytes

    def _http_range_get(self, url: str, start_byte: int, end_byte_inclusive: int) -> bytes:
        req_len = end_byte_inclusive - start_byte + 1
        if req_len <= 0 or req_len > HARD_MAX_SINGLE_REQUEST_BYTES:
            raise ValueError(f"Invalid or oversized single request length: {req_len}")
        if self.current_total_bytes() + req_len > HARD_MAX_ACQUISITION_BYTES:
            raise RuntimeError("Hard 2.0 GiB Phase N acquisition budget exceeded — aborting!")
        for attempt in range(4):
            try:
                req = urllib.request.Request(
                    url,
                    headers={
                        "Range": f"bytes={start_byte}-{end_byte_inclusive}",
                        "User-Agent": "llmopt-phase-n-scientific-audit/1.0",
                    },
                )
                with urllib.request.urlopen(req, timeout=90) as resp:
                    data = resp.read()
                if len(data) != req_len:
                    raise RuntimeError(f"Expected {req_len} bytes from Range, got {len(data)}")
                return data
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(1.5 * (attempt + 1))
        raise RuntimeError("Unreachable")

    def _get_shard_data_base(self, repo_id: str, rev: str, shard_name: str, local_tag: str) -> tuple[int, dict[str, Any]]:
        hdr_path = self.cache_root / local_tag / f"{shard_name}.header.json"
        url = f"https://huggingface.co/{repo_id}/resolve/{rev}/{shard_name}"
        key = (repo_id, rev, shard_name)
        if key not in self.shard_data_base_cache:
            b8 = self._http_range_get(url, 0, 7)
            (hlen,) = struct.unpack("<Q", b8)
            self.shard_data_base_cache[key] = 8 + int(hlen)
            if not hdr_path.exists():
                hdr_path.parent.mkdir(parents=True, exist_ok=True)
                raw_hdr = self._http_range_get(url, 8, 8 + int(hlen) - 1)
                hdr_path.write_bytes(raw_hdr)
        hdr_dict = json.loads(hdr_path.read_text(encoding="utf-8"))
        return self.shard_data_base_cache[key], hdr_dict

    def fetch_tensor_or_row_slice(
        self,
        local_tag: str,
        repo_id: str,
        rev: str,
        shard_name: str,
        tensor_key: str,
        max_rows: int | None = None,
    ) -> np.ndarray:
        """Fetch an exact tensor (or contiguous leading `max_rows` row-slice) via HTTP `Range`
        without downloading the multi-GB shard, verify SHA-256, and decode to `float32` or `uint8`."""
        data_base, hdr = self._get_shard_data_base(repo_id, rev, shard_name, local_tag)
        meta = hdr[tensor_key]
        dtype_s: str = meta["dtype"]
        full_shape: list[int] = [int(x) for x in meta["shape"]]
        off0, off1 = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
        elem_bytes = {"U8": 1, "BF16": 2, "F16": 2, "F32": 4}[dtype_s]

        if max_rows is not None and len(full_shape) == 2 and max_rows < full_shape[0]:
            sliced_shape = [int(max_rows), full_shape[1]]
            byte_len = int(max_rows) * full_shape[1] * elem_bytes
        else:
            sliced_shape = list(full_shape)
            byte_len = off1 - off0

        safe_key = tensor_key.replace(".", "__")
        suffix = f"__top{sliced_shape[0]}r" if sliced_shape != full_shape else ""
        rel_str = f"slices/{local_tag}/{safe_key}{suffix}.{dtype_s.lower()}.bin"
        out_file = self.cache_root / rel_str

        http_start = data_base + off0
        http_end = http_start + byte_len - 1

        if out_file.exists() and out_file.stat().st_size == byte_len:
            raw = out_file.read_bytes()
        else:
            out_file.parent.mkdir(parents=True, exist_ok=True)
            url = f"https://huggingface.co/{repo_id}/resolve/{rev}/{shard_name}"
            raw = self._http_range_get(url, http_start, http_end)
            out_file.write_bytes(raw)

        sha = hashlib.sha256(raw).hexdigest()
        self.records[rel_str] = {
            "local_relpath": rel_str,
            "repo_id": repo_id,
            "revision": rev,
            "shard_file": shard_name,
            "tensor_key": tensor_key,
            "dtype": dtype_s,
            "full_shape": full_shape,
            "acquired_shape": sliced_shape,
            "http_byte_start": http_start,
            "http_byte_end": http_end,
            "byte_length": byte_len,
            "sha256": sha,
        }

        if dtype_s == "U8":
            return np.frombuffer(raw, dtype=np.uint8).reshape(sliced_shape).copy()
        if dtype_s == "F32":
            return np.frombuffer(raw, dtype="<f4").reshape(sliced_shape).copy()
        if dtype_s == "F16":
            return np.frombuffer(raw, dtype="<f2").astype(np.float32).reshape(sliced_shape).copy()
        # BF16 -> FP32 exact bit-shift (`u16 << 16` viewed as `float32`):
        u16 = np.frombuffer(raw, dtype="<u2")
        f32 = (u16.astype(np.uint32) << 16).view(np.float32)
        return f32.reshape(sliced_shape).copy()

    def fetch_expert_mxfp4(
        self,
        local_tag: str,
        repo_id: str,
        rev: str,
        shard_name: str,
        layer_idx: int,
        expert_idx: int,
    ) -> dict[str, Any]:
        pfx = f"language_model.model.layers.{layer_idx}.block_sparse_moe.experts.{expert_idx}"
        out: dict[str, Any] = {}
        for mat_nm in ("w1", "w2", "w3"):
            wp = self.fetch_tensor_or_row_slice(local_tag, repo_id, rev, shard_name, f"{pfx}.{mat_nm}.weight_packed")
            ws = self.fetch_tensor_or_row_slice(local_tag, repo_id, rev, shard_name, f"{pfx}.{mat_nm}.weight_scale")
            out[f"{mat_nm}_packed"] = wp
            out[f"{mat_nm}_scale"] = ws
            out[mat_nm] = decode_ocp_mxfp4_tensor(wp, ws)
        return out

    def ensure_smollm2_135m_bf16(self) -> Path:
        sm_dir = self.cache_root / "smollm2_135m"
        sm_dir.mkdir(parents=True, exist_ok=True)
        for fname in ("config.json", "model.safetensors"):
            fpath = sm_dir / fname
            if not fpath.exists() or fpath.stat().st_size == 0:
                url = f"https://huggingface.co/{SMOLLM2_REPO}/resolve/{SMOLLM2_REV}/{fname}"
                req = urllib.request.Request(url, headers={"User-Agent": "llmopt-phase-n-scientific-audit/1.0"})
                with urllib.request.urlopen(req, timeout=180) as resp:
                    content_len = int(resp.headers.get("Content-Length", "0"))
                    if self.current_total_bytes() + content_len > HARD_MAX_ACQUISITION_BYTES:
                        raise RuntimeError("2.0 GiB budget cap exceeded on SmolLM2-135M")
                    data = resp.read()
                fpath.write_bytes(data)
            sha = hashlib.sha256(fpath.read_bytes()).hexdigest()
            rel = f"smollm2_135m/{fname}"
            self.records[rel] = {
                "local_relpath": rel,
                "repo_id": SMOLLM2_REPO,
                "revision": SMOLLM2_REV,
                "shard_file": fname,
                "tensor_key": "*complete_small_bf16_model*" if fname.endswith(".safetensors") else "*config*",
                "dtype": "BF16" if fname.endswith(".safetensors") else "JSON",
                "full_shape": [],
                "acquired_shape": [],
                "http_byte_start": 0,
                "http_byte_end": fpath.stat().st_size - 1,
                "byte_length": fpath.stat().st_size,
                "sha256": sha,
            }
        return sm_dir

    def flush_manifest(self) -> dict[str, Any]:
        tot_b = self.current_total_bytes()
        assert tot_b <= HARD_MAX_ACQUISITION_BYTES, f"Budget {tot_b} > {HARD_MAX_ACQUISITION_BYTES}!"
        manifest_obj = {
            "phase": "Phase_N_2026_12_13_Cross_Architecture_Selective_Acquisition",
            "hard_budget_ceiling_bytes": HARD_MAX_ACQUISITION_BYTES,
            "cumulative_acquired_bytes": tot_b,
            "cumulative_acquired_mib": round(tot_b / float(1 << 20), 3),
            "budget_utilization_pct": round(100.0 * tot_b / float(HARD_MAX_ACQUISITION_BYTES), 3),
            "complete_kimi_shards_downloaded": 0,
            "remote_python_code_executed": False,
            "pinned_revisions": {
                KIMI_K3_REPO: KIMI_K3_REV,
                KIMI_K31_REPO: KIMI_K31_REV,
                SMOLLM2_REPO: SMOLLM2_REV,
            },
            "slices_count": len(self.records),
            "slices": [self.records[k] for k in sorted(self.records.keys())],
        }
        raw_txt = json.dumps(manifest_obj, indent=2) + "\n"
        self.manifest_path.write_text(raw_txt, encoding="utf-8")
        return {
            "hard_budget_ceiling_bytes": HARD_MAX_ACQUISITION_BYTES,
            "cumulative_acquired_bytes": tot_b,
            "cumulative_acquired_mib": round(tot_b / float(1 << 20), 3),
            "budget_utilization_pct": round(100.0 * tot_b / float(HARD_MAX_ACQUISITION_BYTES), 3),
            "complete_kimi_shards_downloaded": 0,
            "remote_python_code_executed": False,
            "slices_recorded_count": len(self.records),
            "provenance_manifest_sha256": hashlib.sha256(raw_txt.encode("utf-8")).hexdigest(),
            "pinned_revisions": manifest_obj["pinned_revisions"],
        }


# ==============================================================================
# Operator Geometry Metrics (Uniform Across Levels A, B, and C!)
# ==============================================================================


def _fwht_rows_power2(mat: np.ndarray, blk: int = 128) -> np.ndarray:
    """Fast block-128 Hadamard column mixing to measure `QuaRot` outlier crest equalization."""
    r, c = mat.shape
    c_use = (c // blk) * blk
    x = mat[:, :c_use].astype(np.float64).reshape(-1, blk).copy()
    h = 1
    while h < blk:
        for i in range(0, blk, h * 2):
            a = x[:, i : i + h].copy()
            b = x[:, i + h : i + 2 * h].copy()
            x[:, i : i + h] = a + b
            x[:, i + h : i + 2 * h] = a - b
        h *= 2
    x /= math.sqrt(float(blk))
    return x.reshape(r, c_use)


def compute_operator_geometry_fingerprint(
    label: str,
    arch_group: str,
    role: str,
    provenance_tier: str,
    mat_f32: np.ndarray,
    svd_max_dim: int = 1536,
) -> dict[str, Any]:
    """Compute scale-normalized spectral, block-KL, outlier-crest, Hadamard-equalization, and
    matched-byte `WRPR\\x02` metrics on a 2D operator `mat_f32`."""
    w = np.asarray(mat_f32, dtype=np.float32)
    rows, cols = w.shape
    # Full-matrix block-128 Tier-0 sensitivity KL & outlier crest factor (on complete acquired tensor!):
    flat = w.reshape(-1).astype(np.float64)
    n_b128 = flat.size // 128
    blk_e = np.mean(flat[: n_b128 * 128].reshape(n_b128, 128) ** 2, axis=1)
    am_b = max(float(np.mean(blk_e)), 1e-30)
    q_b = np.maximum(blk_e / (n_b128 * am_b), 1e-300)
    kl_blk128 = float(np.sum((1.0 / n_b128) * np.log((1.0 / n_b128) / q_b)))

    rms = max(math.sqrt(float(np.mean(flat * flat))), 1e-30)
    crest_raw = float(np.max(np.abs(flat))) / rms
    wh = _fwht_rows_power2(w[: min(rows, 512), : min(cols, 1024)], blk=128)
    crest_had = float(np.max(np.abs(wh))) / max(math.sqrt(float(np.mean(wh * wh))), 1e-30)

    # Exact SVD on `[min(rows, svd_max_dim), min(cols, svd_max_dim)]` top-left subblock (or full matrix when <= 1536!):
    r_s = min(rows, svd_max_dim)
    c_s = min(cols, svd_max_dim)
    w_sub = w[:r_s, :c_s].astype(np.float64)
    d_min = min(r_s, c_s)
    sv = np.linalg.svd(w_sub, compute_uv=False)
    sv2 = sv * sv
    tot_e = max(float(np.sum(sv2)), 1e-30)

    stable_rank = tot_e / max(float(sv2[0]), 1e-30)
    p_sv = np.maximum(sv2 / tot_e, 1e-300)
    spec_ent = -float(np.sum(p_sv * np.log(p_sv)))
    eff_rank = math.exp(spec_ent)

    k1 = max(1, int(round(0.01 * d_min)))
    k5 = max(1, int(round(0.05 * d_min)))
    k10 = max(1, int(round(0.10 * d_min)))
    top1_pct = 100.0 * float(np.sum(sv2[:k1])) / tot_e
    top5_pct = 100.0 * float(np.sum(sv2[:k5])) / tot_e
    top10_pct = 100.0 * float(np.sum(sv2[:k10])) / tot_e

    # Matched-byte cold `WRPR\x02` (`[512, 512]` or `[rt, ct]` slice: `4b` vs `4b + r=16 INT8` vs `5b`):
    rt = min((r_s // 64) * 64, 512) if r_s >= 64 else max(4, (r_s // 4) * 4)
    ct = min((c_s // 64) * 64, 512) if c_s >= 64 else max(4, c_s)
    r_wr = min(16, rt // 2, ct // 2)
    wt_sl = w_sub[:rt, :ct]
    sl_4 = [(i * (rt // 4), (i + 1) * (rt // 4)) for i in range(4)]
    b4 = pack_wrpr_v2_container(wt_sl, sl_4, [4, 4, 4, 4], rank_r=0, block_size=64)
    b5 = pack_wrpr_v2_container(wt_sl, sl_4, [5, 5, 5, 5], rank_r=0, block_size=64)
    bwr = pack_wrpr_v2_container(wt_sl, sl_4, [4, 4, 4, 4], rank_r=r_wr, factor_bits=8, block_size=64)
    wn = max(float(np.linalg.norm(wt_sl, ord="fro")), 1e-30)
    e4 = float(np.linalg.norm(wt_sl - cold_unpack_wrpr_v2_container(b4)["w_repaired"], ord="fro")) / wn
    e5 = float(np.linalg.norm(wt_sl - cold_unpack_wrpr_v2_container(b5)["w_repaired"], ord="fro")) / wn
    ewr = float(np.linalg.norm(wt_sl - cold_unpack_wrpr_v2_container(bwr)["w_repaired"], ord="fro")) / wn

    return {
        "operator_label": label,
        "architecture_group": arch_group,
        "role": role,
        "provenance_tier": provenance_tier,
        "acquired_shape": [rows, cols],
        "svd_window_shape": [r_s, c_s],
        "stable_rank": round(stable_rank, 3),
        "stable_rank_norm_pct": round(100.0 * stable_rank / float(d_min), 3),
        "spectral_effective_rank_norm_pct": round(100.0 * eff_rank / float(d_min), 3),
        "top1pct_sv_energy_pct": round(top1_pct, 3),
        "top5pct_sv_energy_pct": round(top5_pct, 3),
        "top10pct_sv_energy_pct": round(top10_pct, 3),
        "tier0_block128_kl_nats": round(kl_blk128, 5),
        "raw_outlier_crest_factor": round(crest_raw, 3),
        "hadamard128_crest_factor": round(crest_had, 3),
        "hadamard_crest_reduction_x": round(crest_raw / max(crest_had, 1e-12), 3),
        "wrpr_512slice_rel_fro_4b": round(e4, 6),
        "wrpr_512slice_rel_fro_4b_r16": round(ewr, 6),
        "wrpr_512slice_rel_fro_5b": round(e5, 6),
        "wrpr_r16_gain_over_4b_x": round(e4 / max(ewr, 1e-12), 4),
    }


def _deq_mlx_u32_4bit_np(w_u32: torch.Tensor, scales: torch.Tensor, biases: torch.Tensor, grp_sz: int = 64) -> np.ndarray:
    if w_u32.ndim == 3:
        w_u32 = w_u32[0]
        scales = scales[0]
        biases = biases[0]
    rows, pcols = w_u32.shape
    u = w_u32.to(torch.int64)
    nibs = torch.stack([(u >> (4 * k)) & 0xF for k in range(8)], dim=-1).reshape(rows, pcols * 8).to(torch.float32)
    sc = scales.to(torch.float32).repeat_interleave(grp_sz, dim=1)[:, : nibs.shape[1]]
    bi = biases.to(torch.float32).repeat_interleave(grp_sz, dim=1)[:, : nibs.shape[1]]
    return (nibs * sc + bi).numpy()


def run_cross_architecture_kimi_k3_k31_and_provenance_study(repo_root: Path) -> dict[str, Any]:
    """Execute all 4 Suite-5 studies (`§§20–23`) under strict `< 2.0 GiB` external acquisition."""
    cache_root = repo_root / "checkpoints" / "kimi_phase_n_2026_12_13"
    acq = _BoundedSelectiveAcquirer(cache_root)

    # ------------------------------------------------------------------
    # STEP 1: Selective HTTP-Range Acquisition of Kimi-K3, Kimi-K3.1-Pro, & SmolLM2-135M BF16
    # ------------------------------------------------------------------
    sm_dir = acq.ensure_smollm2_135m_bf16()

    # Shard mapping verified from preflight `.header.json` files:
    # - `model-00002-of-000096.safetensors` -> `layers.1` (Early KDA + LatentMoE)
    # - `model-00004-of-000096.safetensors` -> `layers.3` (Early MLA [+ DSA in K3.1] + LatentMoE)
    # - `model-00044-of-000096.safetensors` -> `layers.43` (Middle MLA [+ DSA in K3.1] + LatentMoE)
    # - `model-00045-of-000096.safetensors` -> `layers.44` (Middle KDA + LatentMoE)
    # - `model-00089-of-000096.safetensors` -> `layers.88` (Late KDA + LatentMoE)
    # - `model-00093-of-000096.safetensors` -> `layers.92` (Final MLA [+ DSA in K3.1] + LatentMoE)
    kda_layer_shards = [(1, "model-00002-of-000096.safetensors"), (44, "model-00045-of-000096.safetensors"), (88, "model-00089-of-000096.safetensors")]
    mla_layer_shards = [(3, "model-00004-of-000096.safetensors"), (43, "model-00044-of-000096.safetensors"), (92, "model-00093-of-000096.safetensors")]

    k3_tensors: dict[str, np.ndarray] = {}
    k31_tensors: dict[str, np.ndarray] = {}

    for tag, repo, rev, store in (
        ("k3", KIMI_K3_REPO, KIMI_K3_REV, k3_tensors),
        ("k31", KIMI_K31_REPO, KIMI_K31_REV, k31_tensors),
    ):
        for lyr, sh in kda_layer_shards:
            lp = f"language_model.model.layers.{lyr}"
            store[f"L{lyr}.f_a_proj"] = acq.fetch_tensor_or_row_slice(tag, repo, rev, sh, f"{lp}.self_attn.f_a_proj.weight")
            store[f"L{lyr}.f_b_proj"] = acq.fetch_tensor_or_row_slice(tag, repo, rev, sh, f"{lp}.self_attn.f_b_proj.weight")
            store[f"L{lyr}.b_proj"] = acq.fetch_tensor_or_row_slice(tag, repo, rev, sh, f"{lp}.self_attn.b_proj.weight")
            store[f"L{lyr}.A_log"] = acq.fetch_tensor_or_row_slice(tag, repo, rev, sh, f"{lp}.self_attn.A_log")
            if lyr == 44:
                store["L44.kda_q_proj_1024"] = acq.fetch_tensor_or_row_slice(
                    tag, repo, rev, sh, f"{lp}.self_attn.q_proj.weight", max_rows=1024
                )

        for lyr, sh in mla_layer_shards:
            lp = f"language_model.model.layers.{lyr}"
            store[f"L{lyr}.kv_a_proj"] = acq.fetch_tensor_or_row_slice(tag, repo, rev, sh, f"{lp}.self_attn.kv_a_proj_with_mqa.weight")
            store[f"L{lyr}.q_a_proj"] = acq.fetch_tensor_or_row_slice(tag, repo, rev, sh, f"{lp}.self_attn.q_a_proj.weight")
            store[f"L{lyr}.kv_b_proj_slice"] = acq.fetch_tensor_or_row_slice(
                tag, repo, rev, sh, f"{lp}.self_attn.kv_b_proj.weight", max_rows=(None if lyr == 43 else 4096)
            )
            store[f"L{lyr}.moe_gate"] = acq.fetch_tensor_or_row_slice(tag, repo, rev, sh, f"{lp}.block_sparse_moe.gate.weight")
            store[f"L{lyr}.moe_gate_bias"] = acq.fetch_tensor_or_row_slice(
                tag, repo, rev, sh, f"{lp}.block_sparse_moe.gate.e_score_correction_bias"
            )
            store[f"L{lyr}.latent_down"] = acq.fetch_tensor_or_row_slice(
                tag, repo, rev, sh, f"{lp}.block_sparse_moe.routed_expert_down_proj.weight", max_rows=(None if lyr == 43 else 1024)
            )
            store[f"L{lyr}.attn_res_proj"] = acq.fetch_tensor_or_row_slice(
                tag, repo, rev, sh, f"{lp}.self_attention_res_proj.weight"
            )
            if lyr == 43:
                store["L43.mla_g_proj_1024"] = acq.fetch_tensor_or_row_slice(
                    tag, repo, rev, sh, f"{lp}.self_attn.g_proj.weight", max_rows=1024
                )
                store["L43.shared_exp_gate_1024"] = acq.fetch_tensor_or_row_slice(
                    tag, repo, rev, sh, f"{lp}.block_sparse_moe.shared_experts.gate_proj.weight", max_rows=1024
                )
            if tag == "k31":  # Kimi-K3.1-Pro newly introduced DSA Indexer!
                store[f"L{lyr}.dsa_wk"] = acq.fetch_tensor_or_row_slice(tag, repo, rev, sh, f"{lp}.self_attn.indexer.wk.weight")
                store[f"L{lyr}.dsa_wq_b"] = acq.fetch_tensor_or_row_slice(tag, repo, rev, sh, f"{lp}.self_attn.indexer.wq_b.weight")
                store[f"L{lyr}.dsa_weights_proj"] = acq.fetch_tensor_or_row_slice(
                    tag, repo, rev, sh, f"{lp}.self_attn.indexer.weights_proj.weight"
                )

    # Acquire 12 complete 3-matrix MXFP4 routed experts (`w1, w2, w3` + `E8M0` scales = `16.74 MiB` each):
    k3_experts_l43 = [
        acq.fetch_expert_mxfp4("k3", KIMI_K3_REPO, KIMI_K3_REV, "model-00044-of-000096.safetensors", 43, e_i)
        for e_i in range(6)
    ]
    k3_experts_l3 = [
        acq.fetch_expert_mxfp4("k3", KIMI_K3_REPO, KIMI_K3_REV, "model-00004-of-000096.safetensors", 3, e_i)
        for e_i in range(2)
    ]
    k3_experts_l92 = [
        acq.fetch_expert_mxfp4("k3", KIMI_K3_REPO, KIMI_K3_REV, "model-00093-of-000096.safetensors", 92, e_i)
        for e_i in range(2)
    ]
    k31_experts_l43 = [
        acq.fetch_expert_mxfp4("k31", KIMI_K31_REPO, KIMI_K31_REV, "model-00044-of-000096.safetensors", 43, e_i)
        for e_i in range(2)
    ]

    acquisition_receipt = acq.flush_manifest()

    # ------------------------------------------------------------------
    # STEP 2: Load Level A & Level B Local Reference Operators (`0` Extra Network Bytes!)
    # ------------------------------------------------------------------
    rng = np.random.default_rng(2026121320)
    atlas_entries: list[dict[str, Any]] = []

    # Level A: Mathematical reference controls (`[1024, 1024]`):
    g_haar = (rng.standard_normal((1024, 1024)) / math.sqrt(1024.0)).astype(np.float32)
    u16 = rng.standard_normal((1024, 16))
    v16 = rng.standard_normal((16, 1024))
    g_lr_bulk = ((u16 * np.geomspace(8.0, 1.5, 16)[None, :]) @ (v16 / 32.0) + 0.08 * g_haar).astype(np.float32)
    g_kron = np.kron(rng.standard_normal((32, 32)) * 0.25, rng.standard_normal((32, 32)) * 0.25).astype(np.float32)
    atlas_entries.append(compute_operator_geometry_fingerprint("LevelA_Gaussian_i.i.d._1024", "LevelA_Synthetic", "unstructured_control", "Exact_FP32", g_haar))
    atlas_entries.append(compute_operator_geometry_fingerprint("LevelA_Rank16_Plus_Bulk_1024", "LevelA_Synthetic", "lowrank_plus_bulk", "Exact_FP32", g_lr_bulk))
    atlas_entries.append(compute_operator_geometry_fingerprint("LevelA_Kronecker_32x32_1024", "LevelA_Synthetic", "kronecker_product", "Exact_FP32", g_kron))

    from safetensors import safe_open

    # Level B1: SmolLM2-135M-Instruct (Native BF16, 30 layers, hidden 576, GQA 9:3, SwiGLU 1536):
    with safe_open(str(sm_dir / "model.safetensors"), framework="pt", device="cpu") as sf_sm:
        sm_l15_q = sf_sm.get_tensor("model.layers.15.self_attn.q_proj.weight").to(torch.float32).numpy()
        sm_l15_v = sf_sm.get_tensor("model.layers.15.self_attn.v_proj.weight").to(torch.float32).numpy()
        sm_l15_gate = sf_sm.get_tensor("model.layers.15.mlp.gate_proj.weight").to(torch.float32).numpy()
        sm_l28_down = sf_sm.get_tensor("model.layers.28.mlp.down_proj.weight").to(torch.float32).numpy()
    atlas_entries.append(compute_operator_geometry_fingerprint("SmolLM2_135M_L15_q_proj", "LevelB_SmolLM2_135M_Dense", "attn_q", "Tier1_Native_BF16", sm_l15_q))
    atlas_entries.append(compute_operator_geometry_fingerprint("SmolLM2_135M_L15_v_proj", "LevelB_SmolLM2_135M_Dense", "attn_v", "Tier1_Native_BF16", sm_l15_v))
    atlas_entries.append(compute_operator_geometry_fingerprint("SmolLM2_135M_L15_mlp_gate", "LevelB_SmolLM2_135M_Dense", "swiglu_gate", "Tier1_Native_BF16", sm_l15_gate))
    atlas_entries.append(compute_operator_geometry_fingerprint("SmolLM2_135M_L28_mlp_down", "LevelB_SmolLM2_135M_Dense", "swiglu_down", "Tier1_Native_BF16", sm_l28_down))

    # Level B2: Qwen2.5-0.5B-Instruct-4bit (locally cached):
    q05_snap = sorted((Path.home() / ".cache/huggingface/hub/models--mlx-community--Qwen2.5-0.5B-Instruct-4bit/snapshots").iterdir())[0]
    with safe_open(str(q05_snap / "model.safetensors"), framework="pt", device="cpu") as sf05:
        q05_l12_q = _deq_mlx_u32_4bit_np(
            sf05.get_tensor("model.layers.12.self_attn.q_proj.weight"),
            sf05.get_tensor("model.layers.12.self_attn.q_proj.scales"),
            sf05.get_tensor("model.layers.12.self_attn.q_proj.biases"),
        )
        q05_l12_gate = _deq_mlx_u32_4bit_np(
            sf05.get_tensor("model.layers.12.mlp.gate_proj.weight"),
            sf05.get_tensor("model.layers.12.mlp.gate_proj.scales"),
            sf05.get_tensor("model.layers.12.mlp.gate_proj.biases"),
        )
    atlas_entries.append(compute_operator_geometry_fingerprint("Qwen25_0p5B_L12_q_proj", "LevelB_Qwen25_0p5B_Dense", "attn_q", "Tier3_PTQ_4Bit", q05_l12_q))
    atlas_entries.append(compute_operator_geometry_fingerprint("Qwen25_0p5B_L12_mlp_gate", "LevelB_Qwen25_0p5B_Dense", "swiglu_gate", "Tier3_PTQ_4Bit", q05_l12_gate))

    # Level B3/C1: Qwen3.8-27B Vendor BF16 Shard 7 (`L22` GDN + `L23` Gated-GQA + SwiGLU):
    q38_sh7 = Path.home() / "qwen_vendor_shards" / "1d4bf0f2" / "model-00007-of-00018.safetensors"
    with safe_open(str(q38_sh7), framework="pt", device="cpu") as sf38:
        q38_l23_v = sf38.get_tensor("model.language_model.layers.23.self_attn.v_proj.weight").to(torch.float32).numpy()
        q38_l23_q = sf38.get_tensor("model.language_model.layers.23.self_attn.q_proj.weight")[:2048, :].to(torch.float32).numpy()
        q38_l22_gdn = sf38.get_tensor("model.language_model.layers.22.linear_attn.in_proj_qkv.weight")[:2048, :].to(torch.float32).numpy()
        q38_l23_mlp = sf38.get_tensor("model.language_model.layers.23.mlp.gate_proj.weight")[:2048, :].to(torch.float32).numpy()
    atlas_entries.append(compute_operator_geometry_fingerprint("Qwen38_27B_L23_v_proj", "LevelC_Qwen38_27B_Hybrid", "attn_v", "Tier1_Native_BF16", q38_l23_v))
    atlas_entries.append(compute_operator_geometry_fingerprint("Qwen38_27B_L23_q_proj_slice", "LevelC_Qwen38_27B_Hybrid", "attn_q_gated", "Tier1_Native_BF16", q38_l23_q))
    atlas_entries.append(compute_operator_geometry_fingerprint("Qwen38_27B_L22_gdn_qkv_slice", "LevelC_Qwen38_27B_Hybrid", "linear_attn_gdn", "Tier1_Native_BF16", q38_l22_gdn))
    atlas_entries.append(compute_operator_geometry_fingerprint("Qwen38_27B_L23_mlp_gate_slice", "LevelC_Qwen38_27B_Hybrid", "swiglu_gate", "Tier1_Native_BF16", q38_l23_mlp))

    # Level B4/C2: Qwen3-30B-A3B-4bit (`48` layers, `128` full-hidden `[768, 2048]` experts, locally cached!):
    q30_snap = sorted((Path.home() / ".cache/huggingface/hub/models--mlx-community--Qwen3-30B-A3B-4bit/snapshots").iterdir())[0]
    q30_wmap = json.loads((q30_snap / "model.safetensors.index.json").read_text())["weight_map"]
    q30_l24_sh = q30_wmap["model.layers.24.mlp.switch_mlp.gate_proj.weight"]
    q30_experts_l24: list[np.ndarray] = []
    with safe_open(str(q30_snap / q30_l24_sh), framework="pt", device="cpu") as sf30:
        w_sw_all = sf30.get_tensor("model.layers.24.mlp.switch_mlp.gate_proj.weight")  # [128, 768, 256]
        s_sw_all = sf30.get_tensor("model.layers.24.mlp.switch_mlp.gate_proj.scales")
        b_sw_all = sf30.get_tensor("model.layers.24.mlp.switch_mlp.gate_proj.biases")
        for ei in range(6):
            q30_experts_l24.append(_deq_mlx_u32_4bit_np(w_sw_all[ei], s_sw_all[ei], b_sw_all[ei]))
        q30_router = _deq_mlx_u32_4bit_np(
            sf30.get_tensor("model.layers.24.mlp.gate.weight"),
            sf30.get_tensor("model.layers.24.mlp.gate.scales"),
            sf30.get_tensor("model.layers.24.mlp.gate.biases"),
        )
    atlas_entries.append(compute_operator_geometry_fingerprint("Qwen3_30B_A3B_L24_RouterGate", "LevelC_Qwen3_30B_MoE128", "moe_router_gate", "Tier3_PTQ_4Bit", q30_router))
    atlas_entries.append(compute_operator_geometry_fingerprint("Qwen3_30B_A3B_L24_Expert0_Gate", "LevelC_Qwen3_30B_MoE128", "moe_routed_expert_gate", "Tier3_PTQ_4Bit", q30_experts_l24[0]))

    # Level C3 & C4: Kimi-K3 (2.8T) & Kimi-K3.1-Pro (2.8T + DSA Indexer):
    # Note explicit architectural factorizations (`KDA` `f_b @ f_a` `[12288, 7168]` exact rank-128 forget gate
    # AND `MLA` `kv_b @ kv_a[:512]` `[32768, 7168]` exact rank-512 compressed KV generator!):
    kda_fb_fa_l44 = k3_tensors["L44.f_b_proj"][:2048, :] @ k3_tensors["L44.f_a_proj"]  # [2048, 7168] exact rank<=128 product!
    mla_kvb_kva_l43 = k3_tensors["L43.kv_b_proj_slice"][:2048, :] @ k3_tensors["L43.kv_a_proj"][:512, :]  # [2048, 7168] exact rank<=512 product!
    atlas_entries.append(compute_operator_geometry_fingerprint("KimiK3_2p8T_L44_KDA_ForgetProduct_fb_fa", "LevelC_KimiK3_2p8T", "kda_factorized_forget_gate", "Tier1_Native_BF16", kda_fb_fa_l44))
    atlas_entries.append(compute_operator_geometry_fingerprint("KimiK3_2p8T_L43_MLA_KVProduct_kvb_kva", "LevelC_KimiK3_2p8T", "mla_factorized_kv_product", "Tier1_Native_BF16", mla_kvb_kva_l43))
    atlas_entries.append(compute_operator_geometry_fingerprint("KimiK3_2p8T_L44_KDA_q_proj_slice", "LevelC_KimiK3_2p8T", "linear_attn_kda_q", "Tier1_Native_BF16", k3_tensors["L44.kda_q_proj_1024"]))
    atlas_entries.append(compute_operator_geometry_fingerprint("KimiK3_2p8T_L43_MLA_kv_a_proj", "LevelC_KimiK3_2p8T", "mla_kv_lora_down", "Tier1_Native_BF16", k3_tensors["L43.kv_a_proj"]))
    atlas_entries.append(compute_operator_geometry_fingerprint("KimiK3_2p8T_L43_MLA_q_a_proj", "LevelC_KimiK3_2p8T", "mla_q_lora_down", "Tier1_Native_BF16", k3_tensors["L43.q_a_proj"]))
    atlas_entries.append(compute_operator_geometry_fingerprint("KimiK3_2p8T_L43_MLA_g_proj_slice", "LevelC_KimiK3_2p8T", "mla_output_gate", "Tier1_Native_BF16", k3_tensors["L43.mla_g_proj_1024"]))
    atlas_entries.append(compute_operator_geometry_fingerprint("KimiK3_2p8T_L43_MoE_RouterGate_896", "LevelC_KimiK3_2p8T", "moe_router_gate", "Tier1_Native_BF16", k3_tensors["L43.moe_gate"]))
    atlas_entries.append(compute_operator_geometry_fingerprint("KimiK3_2p8T_L43_LatentMoE_DownProj_3584x7168", "LevelC_KimiK3_2p8T", "latent_moe_shared_down", "Tier1_Native_BF16", k3_tensors["L43.latent_down"]))
    atlas_entries.append(compute_operator_geometry_fingerprint("KimiK3_2p8T_L43_SharedExpert_Gate_slice", "LevelC_KimiK3_2p8T", "shared_expert_situ_gate", "Tier1_Native_BF16", k3_tensors["L43.shared_exp_gate_1024"]))
    atlas_entries.append(compute_operator_geometry_fingerprint("KimiK3_2p8T_L43_RoutedExpert0_w1_MXFP4", "LevelC_KimiK3_2p8T", "moe_routed_expert_w1_gate", "Tier4_Native_QAT_MXFP4", k3_experts_l43[0]["w1"]))
    atlas_entries.append(compute_operator_geometry_fingerprint("KimiK3_2p8T_L43_RoutedExpert0_w2_MXFP4", "LevelC_KimiK3_2p8T", "moe_routed_expert_w2_down", "Tier4_Native_QAT_MXFP4", k3_experts_l43[0]["w2"]))
    atlas_entries.append(compute_operator_geometry_fingerprint("KimiK3_2p8T_L43_RoutedExpert0_w3_MXFP4", "LevelC_KimiK3_2p8T", "moe_routed_expert_w3_up", "Tier4_Native_QAT_MXFP4", k3_experts_l43[0]["w3"]))
    atlas_entries.append(compute_operator_geometry_fingerprint("KimiK31Pro_2p8T_L43_DSA_Indexer_wk", "LevelC_KimiK31Pro_2p8T", "dsa_indexer_wk", "Tier1_Native_BF16", k31_tensors["L43.dsa_wk"]))
    atlas_entries.append(compute_operator_geometry_fingerprint("KimiK31Pro_2p8T_L43_DSA_Indexer_wq_b", "LevelC_KimiK31Pro_2p8T", "dsa_indexer_wq_b", "Tier1_Native_BF16", k31_tensors["L43.dsa_wq_b"]))
    atlas_entries.append(compute_operator_geometry_fingerprint("KimiK31Pro_2p8T_L43_DSA_Indexer_weights_proj", "LevelC_KimiK31Pro_2p8T", "dsa_indexer_head_weights", "Tier1_Native_BF16", k31_tensors["L43.dsa_weights_proj"]))

    # ------------------------------------------------------------------
    # STEP 3: KIMI-K3-EXPERT-STRUCTURE-CENSUS-0 (`§21`)
    # ------------------------------------------------------------------
    def _nibble_and_scale_entropy(wp: np.ndarray, ws: np.ndarray) -> tuple[float, float, int, int]:
        lo = (wp & 0x0F).reshape(-1)
        hi = ((wp >> 4) & 0x0F).reshape(-1)
        # Canonicalize `-0.0` (`code 8`) with `+0.0` (`code 0`) or report raw 16-symbol nibble entropy:
        bc_nib = np.bincount(np.concatenate([lo, hi]), minlength=16).astype(np.float64)
        p_nib = bc_nib[bc_nib > 0] / float(np.sum(bc_nib))
        h_nib = -float(np.sum(p_nib * np.log2(p_nib)))

        bc_sc = np.bincount(ws.reshape(-1), minlength=256).astype(np.float64)
        p_sc = bc_sc[bc_sc > 0] / float(np.sum(bc_sc))
        h_sc = -float(np.sum(p_sc * np.log2(p_sc)))
        return h_nib, h_sc, int(np.min(ws)), int(np.max(ws))

    expert_role_stats: dict[str, list[dict[str, Any]]] = {"w1": [], "w2": [], "w3": []}
    for lyr_lbl, exp_list in (
        ("K3_L3", k3_experts_l3),
        ("K3_L43", k3_experts_l43),
        ("K3_L92", k3_experts_l92),
        ("K31Pro_L43", k31_experts_l43),
    ):
        for ei, ed in enumerate(exp_list):
            for m_nm in ("w1", "w2", "w3"):
                hn, hs, smin, smax = _nibble_and_scale_entropy(ed[f"{m_nm}_packed"], ed[f"{m_nm}_scale"])
                w_sub = ed[m_nm][:1024, :1024].astype(np.float64)
                sv = np.linalg.svd(w_sub, compute_uv=False)
                sr_pct = 100.0 * float(np.sum(sv * sv) / max(float(sv[0] ** 2), 1e-30)) / 1024.0
                expert_role_stats[m_nm].append(
                    {
                        "layer": lyr_lbl,
                        "expert": ei,
                        "nibble_entropy_bits_of_4": round(hn, 4),
                        "e8m0_scale_entropy_bits": round(hs, 4),
                        "e8m0_min_code": smin,
                        "e8m0_max_code": smax,
                        "sub1024_stable_rank_pct": round(sr_pct, 3),
                    }
                )

    # Inter-Expert Subspace Sharing inside Kimi-K3 L43 `3584`-D LatentMoE Bottleneck (`experts 0..5` same-layer
    # AND cross-layer `L3 e0..1 + L43 e0..1 + L92 e0..1`) vs Gaussian Random `[3072, 3584]` baseline vs Shuffled control vs Qwen3-30B-A3B `2048`-D experts `0..5`!
    r_sub_exp = 32

    def _mean_pairwise_right_subspace_overlap(mats_list: list[np.ndarray], max_rows_svd: int = 1024) -> float:
        vs: list[np.ndarray] = []
        for mt in mats_list:
            _, _, vt = np.linalg.svd(mt[:max_rows_svd, :].astype(np.float64), full_matrices=False)
            vs.append(vt[:r_sub_exp, :].T)  # [D_in, r_sub_exp]
        overlaps = []
        for i in range(len(vs)):
            for j in range(i + 1, len(vs)):
                # Normalized Grassmannian chordal overlap `||V_i^T V_j||_F^2 / r_sub_exp` (`random expectation = r / D_in`!):
                ov = float(np.sum((vs[i].T @ vs[j]) ** 2)) / float(r_sub_exp)
                overlaps.append(ov)
        return float(np.mean(overlaps))

    ov_kimi_w1 = _mean_pairwise_right_subspace_overlap([e["w1"] for e in k3_experts_l43])
    ov_kimi_w3 = _mean_pairwise_right_subspace_overlap([e["w3"] for e in k3_experts_l43])
    # Left-subspace overlap of `w2 [3584, 3072]` in the `3584`-D latent output space (`w2.T` right subspace!):
    ov_kimi_w2_out = _mean_pairwise_right_subspace_overlap([e["w2"].T for e in k3_experts_l43])
    # Cross-layer (`L3`, `L43`, `L92`) inter-expert right-subspace overlap across `3584`-D latent coordinates:
    cross_lyr_exps = [k3_experts_l3[0]["w1"], k3_experts_l43[0]["w1"], k3_experts_l92[0]["w1"]]
    ov_kimi_cross_layer_w1 = _mean_pairwise_right_subspace_overlap(cross_lyr_exps)
    rand_chance_3584 = float(r_sub_exp) / 3584.0
    ov_shuffled_ctrl = _mean_pairwise_right_subspace_overlap(
        [e["w1"][:, rng.permutation(3584)] for e in k3_experts_l43]
    )
    ov_qwen30_gate = _mean_pairwise_right_subspace_overlap(q30_experts_l24, max_rows_svd=768)
    rand_chance_2048 = float(r_sub_exp) / 2048.0

    # Shared-Factor Byte-Charged Test `W_i = U C_i V^T + R_i` across the `6` Kimi-K3 L43 `w1` experts
    # (`[512, 1024]` slice x `6` experts: charging `U, V, C_i` + 3-bit residual vs independent 4-bit!):
    m6_slices = [e["w1"][:512, :1024].astype(np.float64) for e in k3_experts_l43]
    ind_4b_bytes = 0
    ind_4b_errs = []
    sl_512 = [(0, 128), (128, 256), (256, 384), (384, 512)]
    for ms in m6_slices:
        bl4 = pack_wrpr_v2_container(ms, sl_512, [4, 4, 4, 4], rank_r=0, block_size=64)
        ind_4b_bytes += len(bl4)
        ind_4b_errs.append(float(np.linalg.norm(ms - cold_unpack_wrpr_v2_container(bl4)["w_repaired"])) / float(np.linalg.norm(ms)))

    # Shared rank-32 basis `(U_sh [512, 32], V_sh [1024, 32])` INT8 (`(512+1024)*32 + 128 = 49,280 B` once)
    # + `6` FP16 cores `[32, 32]` (`2,048 * 6 = 12,288 B`) + 3-bit residuals (`~204 KB * 6`):
    r_sh_k = 32
    u_st, _, _ = np.linalg.svd(np.hstack(m6_slices), full_matrices=False)
    _, _, vt_st = np.linalg.svd(np.vstack(m6_slices), full_matrices=False)
    ush = u_st[:, :r_sh_k]
    vsh = vt_st[:r_sh_k, :].T
    sh_k_bytes = 32 + (512 + 1024) * r_sh_k + 4 * r_sh_k
    sh_k_errs = []
    for ms in m6_slices:
        core_c = (ush.T @ ms @ vsh).astype(np.float16)
        core_rec = ush @ core_c.astype(np.float64) @ vsh.T
        rem_m = ms - core_rec
        bl3 = pack_wrpr_v2_container(rem_m, sl_512, [3, 3, 3, 3], rank_r=0, block_size=64)
        sh_k_bytes += core_c.nbytes + len(bl3)
        w_rec = core_rec + cold_unpack_wrpr_v2_container(bl3)["w_repaired"]
        sh_k_errs.append(float(np.linalg.norm(ms - w_rec)) / float(np.linalg.norm(ms)))

    expert_census = {
        "routed_expert_role_summary": {
            m_nm: {
                "mean_nibble_entropy_bits_of_4": round(float(np.mean([r["nibble_entropy_bits_of_4"] for r in lst])), 4),
                "mean_e8m0_scale_entropy_bits": round(float(np.mean([r["e8m0_scale_entropy_bits"] for r in lst])), 4),
                "mean_sub1024_stable_rank_pct": round(float(np.mean([r["sub1024_stable_rank_pct"] for r in lst])), 3),
                "per_layer_samples": lst,
            }
            for m_nm, lst in expert_role_stats.items()
        },
        "inter_expert_latent_subspace_sharing_top32": {
            "kimi_k3_l43_w1_right_overlap": round(ov_kimi_w1, 6),
            "kimi_k3_l43_w3_right_overlap": round(ov_kimi_w3, 6),
            "kimi_k3_l43_w2_left_output_overlap": round(ov_kimi_w2_out, 6),
            "random_3584d_grassmann_baseline": round(rand_chance_3584, 6),
            "shuffled_column_control_overlap": round(ov_shuffled_ctrl, 6),
            "kimi_w1_enrichment_over_random_x": round(ov_kimi_w1 / rand_chance_3584, 3),
            "kimi_w2_out_enrichment_over_random_x": round(ov_kimi_w2_out / rand_chance_3584, 3),
            "kimi_k3_cross_layer_l3_l43_l92_w1_right_overlap": round(ov_kimi_cross_layer_w1, 6),
            "kimi_cross_layer_enrichment_over_random_x": round(ov_kimi_cross_layer_w1 / rand_chance_3584, 3),
            "qwen3_30b_a3b_l24_gate_right_overlap": round(ov_qwen30_gate, 6),
            "qwen3_30b_random_2048d_baseline": round(rand_chance_2048, 6),
            "qwen3_30b_enrichment_over_random_x": round(ov_qwen30_gate / rand_chance_2048, 3),
        },
        "shared_factor_6expert_l43_w1_byte_charged_test": {
            "independent_4bit_total_bytes": ind_4b_bytes,
            "shared_rank32_plus_3bit_total_bytes": sh_k_bytes,
            "independent_4bit_mean_rel_fro": round(float(np.mean(ind_4b_errs)), 6),
            "shared_rank32_plus_3bit_mean_rel_fro": round(float(np.mean(sh_k_errs)), 6),
            "shared_factor_net_gain_x": round(float(np.mean(ind_4b_errs)) / max(float(np.mean(sh_k_errs)), 1e-12), 4),
        },
    }

    # ------------------------------------------------------------------
    # STEP 4: KIMI-K3-K31-PAIRED-STRUCTURE-0 (`§22`)
    # ------------------------------------------------------------------
    paired_keys = [
        ("L1.f_a_proj", "early_kda_forget_down"),
        ("L1.f_b_proj", "early_kda_forget_up"),
        ("L1.b_proj", "early_kda_beta_gate"),
        ("L3.kv_a_proj", "early_mla_kv_down"),
        ("L3.q_a_proj", "early_mla_q_down"),
        ("L3.moe_gate", "early_moe_router_896"),
        ("L3.latent_down", "early_latent_moe_down_slice"),
        ("L43.kv_a_proj", "mid_mla_kv_down"),
        ("L43.q_a_proj", "mid_mla_q_down"),
        ("L43.mla_g_proj_1024", "mid_mla_output_gate_slice"),
        ("L43.moe_gate", "mid_moe_router_896"),
        ("L43.latent_down", "mid_latent_moe_down_full"),
        ("L43.shared_exp_gate_1024", "mid_shared_expert_gate_slice"),
        ("L44.f_a_proj", "mid_kda_forget_down"),
        ("L44.f_b_proj", "mid_kda_forget_up"),
        ("L44.kda_q_proj_1024", "mid_kda_q_slice"),
        ("L88.f_a_proj", "late_kda_forget_down"),
        ("L88.f_b_proj", "late_kda_forget_up"),
        ("L92.kv_a_proj", "final_mla_kv_down"),
        ("L92.q_a_proj", "final_mla_q_down"),
        ("L92.moe_gate", "final_moe_router_896"),
        ("L92.latent_down", "final_latent_moe_down_slice"),
    ]

    paired_bf16_rows = []
    for pk, role_d in paired_keys:
        a = k3_tensors[pk].astype(np.float64)
        b = k31_tensors[pk].astype(np.float64)
        na = max(float(np.linalg.norm(a)), 1e-30)
        nb = max(float(np.linalg.norm(b)), 1e-30)
        rel_delta = float(np.linalg.norm(b - a)) / na
        cos_ab = float(np.sum(a * b)) / (na * nb)
        # Top-16 right singular subspace overlap on `[:512, :1024]` window:
        ra, ca = min(a.shape[0], 512), min(a.shape[1], 1024)
        _, _, vta = np.linalg.svd(a[:ra, :ca], full_matrices=False)
        _, _, vtb = np.linalg.svd(b[:ra, :ca], full_matrices=False)
        r_ov = min(16, vta.shape[0])
        sub_ov = float(np.sum((vta[:r_ov, :] @ vtb[:r_ov, :].T) ** 2)) / float(r_ov)
        paired_bf16_rows.append(
            {
                "operator_key": pk,
                "role": role_d,
                "shape": list(a.shape),
                "k3_to_k31_rel_fro_delta": round(rel_delta, 6),
                "k3_to_k31_cosine_similarity": round(cos_ab, 6),
                "top16_right_subspace_overlap": round(sub_ov, 6),
            }
        )

    # Paired MXFP4 Routed Expert Comparison (`K3` vs `K3.1-Pro` `L43 experts.{0, 1}.{w1, w2, w3}`):
    paired_mxfp4_rows = []
    for ei in range(2):
        for m_nm in ("w1", "w2", "w3"):
            wp3 = k3_experts_l43[ei][f"{m_nm}_packed"]
            ws3 = k3_experts_l43[ei][f"{m_nm}_scale"]
            w3_f = k3_experts_l43[ei][m_nm].astype(np.float64)
            wp31 = k31_experts_l43[ei][f"{m_nm}_packed"]
            ws31 = k31_experts_l43[ei][f"{m_nm}_scale"]
            w31_f = k31_experts_l43[ei][m_nm].astype(np.float64)

            nib3 = np.concatenate([(wp3 & 0x0F).reshape(-1), ((wp3 >> 4) & 0x0F).reshape(-1)])
            nib31 = np.concatenate([(wp31 & 0x0F).reshape(-1), ((wp31 >> 4) & 0x0F).reshape(-1)])
            exact_nib_match = float(np.mean(nib3 == nib31))
            exact_scale_match = float(np.mean(ws3 == ws31))
            rel_d = float(np.linalg.norm(w31_f - w3_f)) / max(float(np.linalg.norm(w3_f)), 1e-30)
            cos_d = float(np.sum(w3_f * w31_f)) / (
                max(float(np.linalg.norm(w3_f)), 1e-30) * max(float(np.linalg.norm(w31_f)), 1e-30)
            )
            paired_mxfp4_rows.append(
                {
                    "layer": 43,
                    "expert": ei,
                    "matrix": m_nm,
                    "exact_e2m1_nibble_agreement_rate": round(exact_nib_match, 6),
                    "exact_e8m0_scale_agreement_rate": round(exact_scale_match, 6),
                    "dequantized_rel_fro_delta": round(rel_d, 6),
                    "dequantized_cosine_similarity": round(cos_d, 6),
                }
            )

    # K3.1-Pro Newly Added DSA Indexer Anatomy Across Depth (`L3`, `L43`, `L92`):
    dsa_depth_rows = []
    for lyr_d in (3, 43, 92):
        wk_d = k31_tensors[f"L{lyr_d}.dsa_wk"].astype(np.float64)          # [128, 7168]
        wqb_d = k31_tensors[f"L{lyr_d}.dsa_wq_b"].astype(np.float64)       # [4096, 1536]
        wpr_d = k31_tensors[f"L{lyr_d}.dsa_weights_proj"].astype(np.float64)  # [32, 7168]
        sv_wk = np.linalg.svd(wk_d, compute_uv=False)
        sv_wpr = np.linalg.svd(wpr_d, compute_uv=False)
        sv_wqb = np.linalg.svd(wqb_d[:1024, :1536], compute_uv=False)
        dsa_depth_rows.append(
            {
                "layer": lyr_d,
                "wk_128x7168_stable_rank_of_128": round(float(np.sum(sv_wk**2) / (sv_wk[0] ** 2)), 3),
                "weights_proj_32x7168_stable_rank_of_32": round(float(np.sum(sv_wpr**2) / (sv_wpr[0] ** 2)), 3),
                "wq_b_sub1024x1536_stable_rank": round(float(np.sum(sv_wqb**2) / (sv_wqb[0] ** 2)), 3),
            }
        )

    # ------------------------------------------------------------------
    # STEP 5: QUANTIZATION-PROVENANCE-CONTROL-0 (`§23` — 6-Tier Provenance Taxonomy)
    # Compare all 6 provenance tiers on matched `[512, 1024]` real operators:
    #   Subject 1: SmolLM2-135M Native BF16 `L15 mlp.gate_proj [512, 576->512]`
    #   Subject 2: Qwen3.8-27B Native Vendor BF16 `L23 self_attn.v_proj [512, 1024]`
    #   Subject 3: Kimi-K3 2.8T Native BF16 `L43 LatentMoE down_proj [512, 1024]`
    #   Subject 4: Kimi-K3 2.8T Native QAT MXFP4 `L43 expert.0.w1 [512, 1024]` (discrete QAT ground truth!)
    # ------------------------------------------------------------------
    provenance_subjects = [
        ("SmolLM2_135M_L15_MLP_NativeBF16", sm_l15_gate[:512, :512], "NATIVE_BF16"),
        ("Qwen38_27B_L23_vproj_VendorBF16", q38_l23_v[:512, :1024], "NATIVE_BF16"),
        ("KimiK3_2p8T_L43_LatentDown_NativeBF16", k3_tensors["L43.latent_down"][:512, :1024], "NATIVE_BF16"),
        ("KimiK3_2p8T_L43_Expert0_w1_NativeQAT_MXFP4", k3_experts_l43[0]["w1"][:512, :1024], "NATIVE_QAT_MXFP4"),
    ]

    provenance_control_rows = []
    for subj_nm, w_ref_32, native_kind in provenance_subjects:
        w_ref = w_ref_32.astype(np.float64)
        r_p, c_p = w_ref.shape
        sl_p = [(i * (r_p // 4), (i + 1) * (r_p // 4)) for i in range(4)]
        ref_n = max(float(np.linalg.norm(w_ref, ord="fro")), 1e-30)

        # Tier 1: Native Stored Reference (BF16 = 2 B/el, Native MXFP4 = 0.53125 B/el)
        t1_bytes = (r_p * c_p) // 2 + (r_p * c_p) // 32 if native_kind == "NATIVE_QAT_MXFP4" else 2 * r_p * c_p
        sv_t1 = np.linalg.svd(w_ref, compute_uv=False)
        sr_t1 = float(np.sum(sv_t1**2) / (sv_t1[0] ** 2))

        # Tier 2: Upcast FP32 Copy (`4 B/el` -> 0.0 spectrum change, 2x..7.5x storage inflation!)
        w_fp32_copy = w_ref_32.astype(np.float32).astype(np.float64)
        t2_diff = float(np.linalg.norm(w_fp32_copy - w_ref, ord="fro")) / ref_n

        # Tier 3: PTQ Symmetric Block-64 4-Bit (`WRPR\x02` `4b, r=0`)
        bl_t3 = pack_wrpr_v2_container(w_ref, sl_p, [4, 4, 4, 4], rank_r=0, block_size=64)
        w_t3 = cold_unpack_wrpr_v2_container(bl_t3)["w_repaired"]
        err_t3 = float(np.linalg.norm(w_ref - w_t3, ord="fro")) / ref_n
        sv_res_t3 = np.linalg.svd(w_ref - w_t3, compute_uv=False)
        top16_res_share_t3 = float(np.sum(sv_res_t3[:16] ** 2)) / max(float(np.sum(sv_res_t3**2)), 1e-30)

        # Tier 4: OCP MXFP4 (`E2M1 + E8M0` block-32) round-trip!
        # Notice: on `Native QAT MXFP4` (`Subject 4`), re-encoding to OCP `MXFP4` should be NEAR-IDEMPOTENT (`err ~ 0.0`!),
        # whereas on `Native BF16` (`Subjects 1..3`), PTQ `MXFP4` introduces genuine quantization error!
        wp_mx, ws_mx, w_t4_32 = quantize_to_ocp_mxfp4_roundtrip(w_ref_32)
        w_t4 = w_t4_32.astype(np.float64)
        err_t4 = float(np.linalg.norm(w_ref - w_t4, ord="fro")) / ref_n

        # Tier 5: Double-Requantized Low-Bit (`MXFP4 -> dequant -> Block-64 Symmetric 4-Bit` mismatched lattice!):
        bl_t5_from_mx = pack_wrpr_v2_container(w_t4, sl_p, [4, 4, 4, 4], rank_r=0, block_size=64)
        w_t5 = cold_unpack_wrpr_v2_container(bl_t5_from_mx)["w_repaired"]
        err_t5_vs_orig = float(np.linalg.norm(w_ref - w_t5, ord="fro")) / ref_n

        # Tier 6: Encoder-Assisted Cold `WRPR\x02` (`4b + r=24 INT8`) vs Matched/Higher-Byte `5b` (`r=0`):
        bl_t6_wrpr = pack_wrpr_v2_container(w_ref, sl_p, [4, 4, 4, 4], rank_r=24, factor_bits=8, block_size=64)
        bl_5b = pack_wrpr_v2_container(w_ref, sl_p, [5, 5, 5, 5], rank_r=0, block_size=64)
        err_t6 = float(np.linalg.norm(w_ref - cold_unpack_wrpr_v2_container(bl_t6_wrpr)["w_repaired"], ord="fro")) / ref_n
        err_5b = float(np.linalg.norm(w_ref - cold_unpack_wrpr_v2_container(bl_5b)["w_repaired"], ord="fro")) / ref_n
        _ = (wp_mx, ws_mx)

        provenance_control_rows.append(
            {
                "subject": subj_nm,
                "native_provenance": native_kind,
                "slice_shape": [r_p, c_p],
                "tier1_native_bytes": t1_bytes,
                "tier1_stable_rank": round(sr_t1, 3),
                "tier2_fp32_upcast_bytes": 4 * r_p * c_p,
                "tier2_fp32_upcast_rel_diff": t2_diff,
                "tier3_ptq_block64_4bit_bytes": len(bl_t3),
                "tier3_ptq_block64_4bit_rel_fro": round(err_t3, 6),
                "tier3_residual_top16_sv_energy_share": round(top16_res_share_t3, 5),
                "tier4_ocp_mxfp4_roundtrip_rel_fro": round(err_t4, 6),
                "tier5_double_requant_mxfp4_then_block64_rel_fro": round(err_t5_vs_orig, 6),
                "tier6_wrpr_v2_4b_r24_bytes": len(bl_t6_wrpr),
                "tier6_wrpr_v2_4b_r24_rel_fro": round(err_t6, 6),
                "baseline_5bit_bytes": len(bl_5b),
                "baseline_5bit_rel_fro": round(err_5b, 6),
            }
        )

    return {
        "bounded_selective_acquisition_and_provenance": acquisition_receipt,
        "cross_architecture_geometry_atlas_0": {
            "operators_analyzed_count": len(atlas_entries),
            "entries": atlas_entries,
        },
        "kimi_k3_expert_structure_census_0": expert_census,
        "kimi_k3_k31_paired_structure_0": {
            "paired_bf16_operators": paired_bf16_rows,
            "paired_l43_mxfp4_routed_experts": paired_mxfp4_rows,
            "k31_pro_dsa_indexer_depth_anatomy": dsa_depth_rows,
        },
        "quantization_provenance_control_0": {
            "fences": {
                "recovers_unknown_pre_qat_training_weights": False,
                "whole_model_kimi_quality_claimed_from_slices": False,
            },
            "subjects": provenance_control_rows,
            "native_mxfp4_idempotent_under_ocp_roundtrip": bool(
                provenance_control_rows[3]["tier4_ocp_mxfp4_roundtrip_rel_fro"] == 0.0
            ),
            "double_requantization_strictly_inflates_error_on_bf16": all(
                r["tier5_double_requant_mxfp4_then_block64_rel_fro"] > r["tier3_ptq_block64_4bit_rel_fro"]
                for r in provenance_control_rows[:3]
            ),
        },
    }
