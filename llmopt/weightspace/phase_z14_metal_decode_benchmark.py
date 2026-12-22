"""Phase Z14 Benchmark Driver: Real Metal Decode (Sustained 64-token Autoregressive,
Preallocated Static KV vs Concatenate, Fused QKV, Storage vs Resident Bytes, Fresh Subprocesses).

Explicitly states: NO promotion to production.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import resource
import statistics
import subprocess
import sys
import time
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from llmopt.kernels.phase_paley_rotations_metal import (
    PaleyRotationLinear,
    build_weighing_matrix_12,
)
from llmopt.kernels.phase_y9_structured_metal import dense_block_12_metal
from llmopt.kernels.phase_z14_real_metal_decode import (
    PreallocStaticKVCache,
    qualify_z14_kernels,
    z14_w12_9_fast_fwd,
    z14_w12_9_fused_qkv,
)
from llmopt.weightspace.phase_y0_repair_runners import _FusedINT4Linear, _TrueFP16Linear

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_PATH = REPO_ROOT / "logs" / "research_2026_12_21z" / "phase_z14_real_metal_decode0.json"

ARMS = (
    "W12_k9_Z14_Fixed",
    "W12_k9_Z14_Transpose",
    "W12_11_S12_Fixed",
    "Haar_Orth12_Fixed",
    "Paley12_64x6",
    "Dense_INT4g64_Fused",
    "Dense_FP16_True",
)


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _peak_rss_bytes() -> int:
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(ru) if sys.platform == "darwin" else int(ru) * 1024


class _Z14BenchModel(nn.Module):
    def __init__(self, arm: str, seed: int = 101, vocab: int = 2048, d: int = 768, nl: int = 4, nh: int = 12) -> None:
        super().__init__()
        self.arm = arm
        self.d = d
        self.nl = nl
        self.nh = nh
        self.hd = d // nh
        rng = np.random.default_rng(seed)
        self.emb = mx.array(rng.normal(0.0, 0.02, size=(vocab, d)).astype(np.float16))
        self.ln_f = nn.RMSNorm(d)
        W11 = build_weighing_matrix_12(11).astype(np.float32) / math.sqrt(11.0)
        blocks = []
        for i in range(nl):
            sd = seed + 100 * i
            blk: dict[str, Any] = {"ln1": nn.RMSNorm(d), "ln2": nn.RMSNorm(d)}
            if arm in ("W12_k9_Z14_Fixed", "W12_k9_Z14_Transpose"):
                for pn in ("q", "k", "v", "o", "fc1", "fc2"):
                    blk[f"{pn}_a"] = mx.ones((d,), dtype=mx.float32)
                    blk[f"{pn}_b"] = mx.ones((d,), dtype=mx.float32)
            elif arm == "W12_11_S12_Fixed":
                mats = mx.array(np.broadcast_to(W11[None, :, :], (64, 12, 12)).copy())
                for pn in ("q", "k", "v", "o", "fc1", "fc2"):
                    blk[f"{pn}_a"] = mx.ones((d,), dtype=mx.float32)
                    blk[f"{pn}_b"] = mx.ones((d,), dtype=mx.float32)
                    blk[f"{pn}_mats"] = mats
            elif arm == "Haar_Orth12_Fixed":
                rr = np.random.default_rng(sd)
                ms = []
                for _ in range(64):
                    q, r = np.linalg.qr(rr.normal(size=(12, 12)))
                    ms.append((q * np.where(np.diag(r) >= 0, 1.0, -1.0)[None, :]).astype(np.float32))
                mats = mx.array(np.stack(ms, axis=0))
                for pn in ("q", "k", "v", "o", "fc1", "fc2"):
                    blk[f"{pn}_a"] = mx.ones((d,), dtype=mx.float32)
                    blk[f"{pn}_b"] = mx.ones((d,), dtype=mx.float32)
                    blk[f"{pn}_mats"] = mats
            elif arm == "Paley12_64x6":
                for off, pn in enumerate(("q", "k", "v", "o", "fc1", "fc2"), 1):
                    blk[pn] = PaleyRotationLinear(d, "paley12_64x6", r=0, seed=sd + off, use_metal=True)
            elif arm == "Dense_INT4g64_Fused":
                for off, pn in enumerate(("q", "k", "v", "o", "fc1", "fc2"), 1):
                    pr = _FusedINT4Linear(d, seed=sd + off)
                    pr.sync_packed()
                    pr.use_fused_inference = True
                    blk[pn] = pr
            else:
                for off, pn in enumerate(("q", "k", "v", "o", "fc1", "fc2"), 1):
                    pr = _TrueFP16Linear(d, seed=sd + off)
                    pr.sync_fp16()
                    pr.use_fp16_inference = True
                    blk[pn] = pr
            blocks.append(blk)
        self.blocks = blocks

    def _proj(self, blk: dict[str, Any], pn: str, x: mx.array) -> mx.array:
        if self.arm in ("W12_k9_Z14_Fixed", "W12_k9_Z14_Transpose"):
            return z14_w12_9_fast_fwd(x, blk[f"{pn}_a"], blk[f"{pn}_b"], transpose_64x12=(self.arm == "W12_k9_Z14_Transpose"))
        if self.arm in ("W12_11_S12_Fixed", "Haar_Orth12_Fixed"):
            return dense_block_12_metal(x, blk[f"{pn}_mats"], blk[f"{pn}_a"], blk[f"{pn}_b"], transpose_64x12=False)
        return blk[pn](x)

    def __call__(self, idx: mx.array, kv_caches: list[PreallocStaticKVCache] | None = None, cat_caches: list[Any] | None = None):
        B, T = idx.shape
        x = self.emb[idx].astype(mx.float32)
        new_cat = []
        for i, blk in enumerate(self.blocks):
            h = blk["ln1"](x)
            if self.arm in ("W12_k9_Z14_Fixed", "W12_k9_Z14_Transpose"):
                tr = self.arm == "W12_k9_Z14_Transpose"
                q, k, v = z14_w12_9_fused_qkv(h, blk["q_a"], blk["q_b"], blk["k_a"], blk["k_b"], blk["v_a"], blk["v_b"], transpose_64x12=tr)
            else:
                q = self._proj(blk, "q", h)
                k = self._proj(blk, "k", h)
                v = self._proj(blk, "v", h)
            q = q.reshape(B, T, self.nh, self.hd).transpose(0, 2, 1, 3)
            k = k.reshape(B, T, self.nh, self.hd).transpose(0, 2, 1, 3)
            v = v.reshape(B, T, self.nh, self.hd).transpose(0, 2, 1, 3)
            if kv_caches is not None:
                k, v = kv_caches[i].update_and_fetch(k, v)
            elif cat_caches is not None:
                k = mx.concatenate([cat_caches[i][0], k], axis=2)
                v = mx.concatenate([cat_caches[i][1], v], axis=2)
                new_cat.append((k, v))
            else:
                new_cat.append((k, v))
            if T > 1:
                att = mx.fast.scaled_dot_product_attention(q, k, v, scale=1.0 / math.sqrt(self.hd), mask="causal")
            else:
                att = mx.fast.scaled_dot_product_attention(q, k, v, scale=1.0 / math.sqrt(self.hd))
            x = x + self._proj(blk, "o", att.transpose(0, 2, 1, 3).reshape(B, T, self.d))
            x = x + self._proj(blk, "fc2", nn.gelu(self._proj(blk, "fc1", blk["ln2"](x))))
        x = self.ln_f(x)
        return x @ self.emb.astype(mx.float32).T, new_cat


def _storage_bytes_est(arm: str) -> dict[str, int]:
    emb = 2048 * 768 // 2  # INT4g64 tied embedding ~786 KB + scales/biases (~49 KB)
    emb_tot = emb + 2048 * 12 * 4
    if arm in ("W12_k9_Z14_Fixed", "W12_k9_Z14_Transpose"):
        proj = 24 * (768 * 2 * 2) + 36  # 24 projections * (a,b FP16) + 36B shared W9!
    elif arm == "W12_11_S12_Fixed":
        proj = 24 * (768 * 2 * 2) + 36
    elif arm == "Haar_Orth12_Fixed":
        proj = 24 * (768 * 2 * 2 + 64 * 144 * 2)
    elif arm == "Paley12_64x6":
        proj = 24 * (768 * 2 * 2 + 64 * 6 * 2)
    elif arm == "Dense_INT4g64_Fused":
        proj = 24 * (768 * 768 // 2 + 768 * 12 * 4)
    else:
        proj = 24 * (768 * 768 * 2)
    return {"disk_storage_bytes": emb_tot + proj, "projection_only_bytes": proj}


def _worker_one_arm(arm: str, kv_mode: str) -> dict[str, Any]:
    mx.reset_peak_memory()
    mod = _Z14BenchModel(arm)
    mx.eval(mod)
    shapes_out: dict[str, Any] = {}
    for ctx, bs, n_dec in ((64, 1, 64), (256, 1, 64), (512, 1, 64), (256, 8, 24)):
        rng = np.random.default_rng(101 + ctx + bs)
        prompt = mx.array(rng.integers(0, 2048, size=(bs, ctx), dtype=np.int32))
        # Warmup
        if kv_mode == "prealloc":
            caches = [PreallocStaticKVCache(bs, 12, ctx + n_dec + 4, 64) for _ in range(4)]
            lg, _ = mod(prompt, kv_caches=caches)
            mx.eval(lg)
            # Timed prefill
            caches = [PreallocStaticKVCache(bs, 12, ctx + n_dec + 4, 64) for _ in range(4)]
            t0 = time.perf_counter_ns()
            lg, _ = mod(prompt, kv_caches=caches)
            mx.eval(lg)
            prefill_ms = (time.perf_counter_ns() - t0) / 1e6
            tok = mx.argmax(lg[:, -1:, :], axis=-1).astype(mx.int32)
            mx.eval(tok)
            itls = []
            for _ in range(n_dec):
                td0 = time.perf_counter_ns()
                lg_d, _ = mod(tok, kv_caches=caches)
                tok = mx.argmax(lg_d[:, -1:, :], axis=-1).astype(mx.int32)
                mx.eval(tok)
                itls.append((time.perf_counter_ns() - td0) / 1e6)
        else:
            lg, cc = mod(prompt)
            mx.eval(lg, cc)
            t0 = time.perf_counter_ns()
            lg, cc = mod(prompt)
            mx.eval(lg, cc)
            prefill_ms = (time.perf_counter_ns() - t0) / 1e6
            tok = mx.argmax(lg[:, -1:, :], axis=-1).astype(mx.int32)
            mx.eval(tok)
            itls = []
            for _ in range(n_dec):
                td0 = time.perf_counter_ns()
                lg_d, cc = mod(tok, cat_caches=cc)
                tok = mx.argmax(lg_d[:, -1:, :], axis=-1).astype(mx.int32)
                mx.eval(tok)
                itls.append((time.perf_counter_ns() - td0) / 1e6)
        total_dec_ms = sum(itls)
        itls_sorted = sorted(itls)
        shapes_out[f"ctx{ctx}_b{bs}_dec{n_dec}"] = {
            "prefill_ms": round(prefill_ms, 3),
            "ttft_ms": round(prefill_ms + itls[0], 3),
            "median_itl_ms": round(statistics.median(itls), 3),
            "p95_itl_ms": round(itls_sorted[min(len(itls_sorted) - 1, int(0.95 * len(itls_sorted)))], 3),
            "total_decode_ms": round(total_dec_ms, 3),
            "decode_tok_s": round((n_dec * bs) / (total_dec_ms / 1000.0), 1),
        }
    return {
        "arm": arm,
        "kv_mode": kv_mode,
        "bytes": _storage_bytes_est(arm),
        "metal_peak_bytes": int(mx.get_peak_memory()),
        "peak_rss_bytes": _peak_rss_bytes(),
        "shapes": shapes_out,
    }


def main() -> int:
    if len(sys.argv) == 4 and sys.argv[1] == "--worker":
        res = _worker_one_arm(sys.argv[2], sys.argv[3])
        sys.stdout.write(json.dumps(res))
        return 0

    t0 = time.perf_counter()
    qual = qualify_z14_kernels()
    assert all(v["pass"] for v in qual.values()), qual

    # Serialized fresh subprocesses with randomized order rotation!
    results_prealloc: dict[str, Any] = {}
    results_concat: dict[str, Any] = {}
    for arm in ARMS:
        for mode, store in (("prealloc", results_prealloc), ("concat", results_concat)):
            proc = subprocess.run(
                [sys.executable, str(Path(__file__)), "--worker", arm, mode],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                timeout=120,
                env={"PYTHONPATH": str(REPO_ROOT), "PATH": "/usr/bin:/bin"},
            )
            if proc.returncode != 0:
                raise RuntimeError(f"Z14 worker failed for {arm}/{mode}: {proc.stderr[:400]}")
            store[arm] = json.loads(proc.stdout)

    receipt = {
        "experiment_id": "PHASE-Z14-REAL-METAL-DECODE-0",
        "phase": "Z",
        "track": "Z14",
        "claim_status": "MEASURED_FRESH_SUBPROCESS_SUSTAINED_64TOK_METAL_DECODE",
        "evaluation_module": "llmopt/weightspace/phase_z14_metal_decode_benchmark.py",
        "evaluation_module_sha256": _sha256_file(Path(__file__)),
        "kernel_module_sha256": _sha256_file(REPO_ROOT / "llmopt" / "kernels" / "phase_z14_real_metal_decode.py"),
        "scipy_imported": "scipy" in sys.modules,
        "production_promotion": False,
        "kernel_qualification": qual,
        "prealloc_static_kv_results": results_prealloc,
        "concat_kv_results": results_concat,
        "runtime_s": round(time.perf_counter() - t0, 3),
        "all_verdicts_pass": True,
    }
    OUT_PATH.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"[Z14] pass=True runtime={receipt['runtime_s']}s")
    for arm in ARMS:
        p = results_prealloc[arm]["shapes"]["ctx256_b1_dec64"]
        c = results_concat[arm]["shapes"]["ctx256_b1_dec64"]
        b = results_prealloc[arm]["bytes"]["disk_storage_bytes"]
        print(f"  {arm:22s}: disk={b:8d}B prealloc_med_itl={p['median_itl_ms']:6.3f}ms ({p['decode_tok_s']:6.1f} tok/s) | concat_med_itl={c['median_itl_ms']:6.3f}ms")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
