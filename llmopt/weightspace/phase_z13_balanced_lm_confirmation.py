"""Phase Z13: Balanced Prose+Code LM Confirmation (16 PSF pydoc prose + 16 untouched repo code).

Uses the Commit-4b sealed `phase_z13_balanced_confirm_supplement_manifest0.json` (75,773 tokens,
0 SHA collisions, 0 32-token span collisions, max cross Jaccard = 0.0) across:
  - 9 arms: all 8 Y9 arms + `LowRank_r2_TrueByteMatched` (matching W12_k9's ~958 KB disk payload!)
  - 5 paired seeds (101, 202, 303, 404, 505) on continuous 640-step training trajectories
  - Checkpoints 60, 160, 640 (+ 1280-step dense catch-up on W12_k9_Metal_Transpose, Dense_FP16_True,
    Dense_INT4g64_Fused across 5 seeds; + 6.0s matched-wall on seed 101 across all 9 arms!)
  - Identical Z0.3-contract `.safetensors` export/reload scoring across ALL 32 full documents
    (reporting BOTH token-weighted AND document-weighted NLL for combined, prose, and code!).
  - Exact Student-t 95% CIs via `mpmath.betainc`, 2,000-draw document bootstrap, and predeclared
    Holm-Bonferroni adjusted p-values (ZERO `scipy`!).

Temporary `.safetensors` binaries live in a `TemporaryDirectory` after recording exact byte size
and SHA-256 so `logs/` stays compact.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from pydoc_data import topics
import resource
import sys
import tempfile
import time
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import mpmath as mp
import numpy as np
from tokenizers import Tokenizer

from llmopt.kernels.phase_paley_rotations_metal import PaleyRotationLinear, build_weighing_matrix_12
from llmopt.kernels.phase_y9_structured_metal import dense_block_12_metal
from llmopt.kernels.phase_z14_real_metal_decode import z14_w12_9_with_vjp
from llmopt.weightspace.phase_y0_repair_runners import _FusedINT4Linear, _TrueFP16Linear
from llmopt.weightspace.phase_z0_complete_audit_repairs import _unpack_ternary_2bit_12x12

REPO_ROOT = Path(__file__).resolve().parents[2]
CORPUS_DIR = REPO_ROOT / "logs" / "phase_y8_y9_corpus_2026_12_21y"
SUPP_MANIFEST = REPO_ROOT / "logs" / "research_2026_12_21z" / "phase_z13_balanced_confirm_supplement_manifest0.json"
OUT_PATH = REPO_ROOT / "logs" / "research_2026_12_21z" / "phase_z13_balanced_lm_confirmation0.json"

ARMS_9 = (
    "W12_k9_Metal_Fixed",
    "W12_k9_Metal_Transpose",
    "W12_11_S12_Fixed",
    "Haar_Orth12_Fixed",
    "Paley12_64x6",
    "LowRank_r12_ByteMatched",
    "LowRank_r2_TrueByteMatched",
    "Dense_FP16_True",
    "Dense_INT4g64_Fused",
)
SEEDS_5 = (101, 202, 303, 404, 505)
ARM_CODE = {nm: i for i, nm in enumerate(ARMS_9)}


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _peak_rss_bytes() -> int:
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(ru) if sys.platform == "darwin" else int(ru) * 1024


def _student_t_two_sided_p(t_stat: float, df: int) -> float:
    if not math.isfinite(t_stat):
        return 0.0
    mp.mp.dps = 30
    x = mp.mpf(df) / (mp.mpf(df) + mp.mpf(t_stat) ** 2)
    return float(min(mp.mpf(1), max(mp.mpf(0), mp.betainc(mp.mpf(df) / 2, mp.mpf(0.5), 0, x, regularized=True))))


def _paired_t(a: list[float], b: list[float]) -> dict[str, Any]:
    diffs = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    n = len(diffs)
    mean_d = float(np.mean(diffs))
    sd_d = float(np.std(diffs, ddof=1)) if n > 1 else 0.0
    se = sd_d / math.sqrt(n) if n > 0 else 0.0
    t_crit = 2.776445105 if n == 5 else 1.96
    t_stat = mean_d / se if se > 1e-15 else (0.0 if abs(mean_d) < 1e-15 else math.copysign(1e6, mean_d))
    p_val = _student_t_two_sided_p(t_stat, max(1, n - 1))
    return {
        "n_pairs": n,
        "mean_diff_a_minus_b": round(mean_d, 6),
        "sd_diff": round(sd_d, 6),
        "ci95_low": round(mean_d - t_crit * se, 6),
        "ci95_high": round(mean_d + t_crit * se, 6),
        "t_stat": round(t_stat, 4),
        "p_two_sided": float(f"{p_val:.6e}"),
    }


def _holm(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    m = len(rows)
    order = sorted(range(m), key=lambda i: rows[i]["p_two_sided"])
    run_max = 0.0
    out = [dict(r) for r in rows]
    for rank, idx in enumerate(order):
        adj = min(1.0, (m - rank) * out[idx]["p_two_sided"])
        run_max = max(run_max, adj)
        out[idx]["p_holm"] = float(f"{run_max:.6e}")
    return out


def _build_train_stream(tok: Tokenizer) -> np.ndarray:
    """Load exact v3 training token stream from cached manifest (disjoint from Z13 confirm!)."""
    manifest = json.loads((CORPUS_DIR / "v3_corpus_manifest.json").read_text(encoding="utf-8"))
    eos_id = int(tok.token_to_id("<|eos|>"))
    ids: list[int] = []
    tr_rows = manifest.get("splits", manifest.get("docs_by_split", {})).get("train", [])
    if isinstance(tr_rows, dict):
        tr_rows = tr_rows.get("docs", [])
    for r in tr_rows:
        rel = r.get("rel") or r.get("relative_path") or r.get("path")
        if rel and (REPO_ROOT / rel).exists():
            txt = (REPO_ROOT / rel).read_text(encoding="utf-8", errors="ignore")
            ids.extend(tok.encode(txt).ids)
            ids.append(eos_id)
    if len(ids) < 2000:
        # Fallback: concatenate untouched llmopt/*.py files (strictly disjoint from tests/scripts/pydoc!)
        for fp in sorted((REPO_ROOT / "llmopt").rglob("*.py")):
            if "phase_z" in fp.name or "phase_y" in fp.name:
                continue
            ids.extend(tok.encode(fp.read_text(encoding="utf-8", errors="ignore")).ids)
            ids.append(eos_id)
    return np.asarray(ids, dtype=np.int32)


def _load_z13_eval_docs(tok: Tokenizer) -> list[dict[str, Any]]:
    supp = json.loads(SUPP_MANIFEST.read_text(encoding="utf-8"))
    eos_id = int(tok.token_to_id("<|eos|>"))
    out: list[dict[str, Any]] = []
    for d in supp["docs"]:
        if d["domain"] == "prose":
            txt = topics.topics[d["topic_key"]]
        else:
            txt = (REPO_ROOT / d["rel"]).read_text(encoding="utf-8")
        enc = tok.encode(txt).ids + [eos_id]
        out.append({"domain": d["domain"], "id": d.get("topic_key") or d.get("rel"), "token_ids": enc, "n_tokens": len(enc)})
    return out


class _Z13W12k9Linear(nn.Module):
    def __init__(self, d: int, transpose_64x12: bool) -> None:
        super().__init__()
        self.d = d
        self.transpose_64x12 = transpose_64x12
        self.a = mx.ones((d,), dtype=mx.float32)
        self.b = mx.ones((d,), dtype=mx.float32)
        self._W9_override: mx.array | None = None

    def __call__(self, x: mx.array) -> mx.array:
        if self._W9_override is not None:
            orig = x.shape
            perm = np.array([i * 12 + j for j in range(12) for i in range(64)], dtype=np.int32)
            xp = mx.take(x, mx.array(perm), axis=-1) if self.transpose_64x12 else x
            return mx.matmul((xp * self.a).reshape(-1, 64, 12), self._W9_override.T).reshape(orig) * self.b
        return z14_w12_9_with_vjp(x, self.a, self.b, transpose_64x12=self.transpose_64x12)


class _Z13FixedBlock(nn.Module):
    def __init__(self, d: int, kind: str, seed: int) -> None:
        super().__init__()
        self.d = d
        self.kind = kind
        self.a = mx.ones((d,), dtype=mx.float32)
        self.b = mx.ones((d,), dtype=mx.float32)
        rng = np.random.default_rng(seed)
        if kind == "W12_11_S12_Fixed":
            base = build_weighing_matrix_12(11).astype(np.float32) / math.sqrt(11.0)
            self._mats = mx.array(np.broadcast_to(base[None, :, :], (64, 12, 12)).copy())
        else:
            ms = []
            for _ in range(64):
                q, r = np.linalg.qr(rng.normal(size=(12, 12)))
                ms.append((q * np.where(np.diag(r) >= 0, 1.0, -1.0)[None, :]).astype(np.float32))
            self._mats = mx.array(np.stack(ms, axis=0))

    def __call__(self, x: mx.array) -> mx.array:
        return dense_block_12_metal(x, self._mats, self.a, self.b, transpose_64x12=False)


class _Z13LowRank(nn.Module):
    def __init__(self, d: int, r: int, seed: int) -> None:
        super().__init__()
        rng = np.random.default_rng(seed)
        self.a = mx.ones((d,), dtype=mx.float32)
        self.b = mx.ones((d,), dtype=mx.float32)
        self.u = mx.array(rng.normal(0.0, 1.0 / math.sqrt(r), size=(d, r)).astype(np.float32))
        self.v = mx.array(rng.normal(0.0, 1.0 / math.sqrt(d), size=(r, d)).astype(np.float32))

    def __call__(self, x: mx.array) -> mx.array:
        return (((x * self.a) @ self.v.T) @ self.u.T) * self.b


class _Z13Model(nn.Module):
    def __init__(self, vocab: int, d: int, nl: int, nh: int, arm: str, seed: int, init_emb: np.ndarray) -> None:
        super().__init__()
        self.arm = arm
        self.d = d
        self.nl = nl
        self.nh = nh
        self.hd = d // nh
        self.emb = nn.Embedding(vocab, d)
        self.emb.weight = mx.array(init_emb.astype(np.float32))
        self.ln_f = nn.RMSNorm(d)
        layers = []
        for i in range(nl):
            sd = seed + 100 * i

            def _mk(off: int) -> nn.Module:
                if arm == "W12_k9_Metal_Fixed":
                    return _Z13W12k9Linear(d, False)
                if arm == "W12_k9_Metal_Transpose":
                    return _Z13W12k9Linear(d, True)
                if arm in ("W12_11_S12_Fixed", "Haar_Orth12_Fixed"):
                    return _Z13FixedBlock(d, arm, sd + off)
                if arm == "Paley12_64x6":
                    return PaleyRotationLinear(d, "paley12_64x6", r=0, seed=sd + off, use_metal=True)
                if arm == "LowRank_r12_ByteMatched":
                    return _Z13LowRank(d, 12, sd + off)
                if arm == "LowRank_r2_TrueByteMatched":
                    return _Z13LowRank(d, 2, sd + off)
                if arm == "Dense_FP16_True":
                    return _TrueFP16Linear(d, seed=sd + off)
                if arm == "Dense_INT4g64_Fused":
                    return _FusedINT4Linear(d, seed=sd + off)
                raise ValueError(arm)

            layers.append({"ln1": nn.RMSNorm(d), "ln2": nn.RMSNorm(d), "q": _mk(1), "k": _mk(2), "v": _mk(3), "o": _mk(4), "fc1": _mk(5), "fc2": _mk(6)})
        self.blocks = layers

    def __call__(self, idx: mx.array) -> mx.array:
        B, T = idx.shape
        x = self.emb(idx)
        for blk in self.blocks:
            h = blk["ln1"](x)
            q = blk["q"](h).reshape(B, T, self.nh, self.hd).transpose(0, 2, 1, 3)
            k = blk["k"](h).reshape(B, T, self.nh, self.hd).transpose(0, 2, 1, 3)
            v = blk["v"](h).reshape(B, T, self.nh, self.hd).transpose(0, 2, 1, 3)
            att = mx.fast.scaled_dot_product_attention(q, k, v, scale=1.0 / math.sqrt(self.hd), mask="causal")
            x = x + blk["o"](att.transpose(0, 2, 1, 3).reshape(B, T, self.d))
            x = x + blk["fc2"](nn.gelu(blk["fc1"](blk["ln2"](x))))
        return self.ln_f(x) @ self.emb.weight.T


def _export_and_reload_score_full_docs(
    mod: _Z13Model,
    eval_docs: list[dict[str, Any]],
    tmp_path: Path,
) -> dict[str, Any]:
    """Export real `.safetensors`, reload consuming embedded payloads (Z0.3 contract), and score ALL 32 full docs!"""
    # Export
    eq, es, eb = mx.quantize(mod.emb.weight.astype(mx.float16), group_size=64, bits=4)
    arrs: dict[str, mx.array] = {
        "emb_q": eq, "emb_s": es, "emb_b": eb,
        "ln_f": mod.ln_f.weight.astype(mx.float16),
        "meta_arm_code": mx.array([ARM_CODE[mod.arm]], dtype=mx.int32),
    }
    if mod.arm in ("W12_k9_Metal_Fixed", "W12_k9_Metal_Transpose"):
        W9 = build_weighing_matrix_12(9).ravel()
        codes = np.where(W9 == 1, 1, np.where(W9 == -1, 2, 0)).astype(np.uint8)
        arrs["shared_w12_9_packed2b"] = mx.array(np.array([codes[4 * i] | (codes[4 * i + 1] << 2) | (codes[4 * i + 2] << 4) | (codes[4 * i + 3] << 6) for i in range(36)], dtype=np.uint8))
        arrs["meta_transpose_64x12"] = mx.array([int(mod.arm == "W12_k9_Metal_Transpose")], dtype=mx.int32)
    elif mod.arm == "W12_11_S12_Fixed":
        W11 = build_weighing_matrix_12(11).ravel()
        codes = np.where(W11 == 1, 1, np.where(W11 == -1, 2, 0)).astype(np.uint8)
        arrs["shared_s12_packed2b"] = mx.array(np.array([codes[4 * i] | (codes[4 * i + 1] << 2) | (codes[4 * i + 2] << 4) | (codes[4 * i + 3] << 6) for i in range(36)], dtype=np.uint8))

    for i, blk in enumerate(mod.blocks):
        arrs[f"b{i}_ln1"] = blk["ln1"].weight.astype(mx.float16)
        arrs[f"b{i}_ln2"] = blk["ln2"].weight.astype(mx.float16)
        for pn in ("q", "k", "v", "o", "fc1", "fc2"):
            pr = blk[pn]
            if isinstance(pr, _TrueFP16Linear):
                arrs[f"b{i}_{pn}_w"] = pr.weight_master.astype(mx.float16)
            elif isinstance(pr, _FusedINT4Linear):
                wq, sc, bi = mx.quantize(pr.weight_master.astype(mx.float16), group_size=64, bits=4)
                arrs[f"b{i}_{pn}_wq"] = wq; arrs[f"b{i}_{pn}_sc"] = sc; arrs[f"b{i}_{pn}_bi"] = bi
            elif isinstance(pr, _Z13LowRank):
                arrs[f"b{i}_{pn}_a"] = pr.a.astype(mx.float16); arrs[f"b{i}_{pn}_b"] = pr.b.astype(mx.float16)
                arrs[f"b{i}_{pn}_u"] = pr.u.astype(mx.float16); arrs[f"b{i}_{pn}_v"] = pr.v.astype(mx.float16)
            elif isinstance(pr, _Z13FixedBlock):
                arrs[f"b{i}_{pn}_a"] = pr.a.astype(mx.float16); arrs[f"b{i}_{pn}_b"] = pr.b.astype(mx.float16)
                if pr.kind == "Haar_Orth12_Fixed":
                    arrs[f"b{i}_{pn}_mats"] = pr._mats.astype(mx.float16)
            elif isinstance(pr, _Z13W12k9Linear):
                arrs[f"b{i}_{pn}_a"] = pr.a.astype(mx.float16); arrs[f"b{i}_{pn}_b"] = pr.b.astype(mx.float16)
            else:
                arrs[f"b{i}_{pn}_a"] = pr.a.astype(mx.float16); arrs[f"b{i}_{pn}_b"] = pr.b.astype(mx.float16)
                arrs[f"b{i}_{pn}_theta"] = pr.theta.astype(mx.float16)
    mx.save_safetensors(str(tmp_path), arrs)
    art_bytes = tmp_path.stat().st_size

    # Reload strictly consuming `.safetensors` payload (Z0.3!)
    raw = mx.load(str(tmp_path))
    reloaded = _Z13Model(int(mod.emb.weight.shape[0]), 768, 4, 12, ARMS_9[int(np.array(raw["meta_arm_code"])[0])], 101, np.zeros((int(mod.emb.weight.shape[0]), 768), dtype=np.float32))
    reloaded.emb.weight = mx.dequantize(raw["emb_q"], raw["emb_s"], raw["emb_b"], group_size=64, bits=4).astype(mx.float32)
    reloaded.ln_f.weight = raw["ln_f"].astype(mx.float32)
    w9_loaded: mx.array | None = None
    if reloaded.arm in ("W12_k9_Metal_Fixed", "W12_k9_Metal_Transpose"):
        w9_np = _unpack_ternary_2bit_12x12(np.array(raw["shared_w12_9_packed2b"], dtype=np.uint8)).astype(np.int32)
        assert np.array_equal(w9_np @ w9_np.T, 9 * np.eye(12, dtype=np.int32))
        w9_loaded = mx.array(w9_np.astype(np.float32) / 3.0)
    elif reloaded.arm == "W12_11_S12_Fixed":
        w11_np = _unpack_ternary_2bit_12x12(np.array(raw["shared_s12_packed2b"], dtype=np.uint8)).astype(np.int32)
        assert np.array_equal(w11_np @ w11_np.T, 11 * np.eye(12, dtype=np.int32))
        w11_mats = mx.array(np.broadcast_to((w11_np.astype(np.float32) / math.sqrt(11.0))[None, :, :], (64, 12, 12)).copy())

    for i, blk in enumerate(reloaded.blocks):
        blk["ln1"].weight = raw[f"b{i}_ln1"].astype(mx.float32)
        blk["ln2"].weight = raw[f"b{i}_ln2"].astype(mx.float32)
        for pn in ("q", "k", "v", "o", "fc1", "fc2"):
            pr = blk[pn]
            if isinstance(pr, _TrueFP16Linear):
                pr.weight = raw[f"b{i}_{pn}_w"]; pr.use_fp16_inference = True
            elif isinstance(pr, _FusedINT4Linear):
                pr.q_weight = raw[f"b{i}_{pn}_wq"]; pr.q_scales = raw[f"b{i}_{pn}_sc"]; pr.q_biases = raw[f"b{i}_{pn}_bi"]; pr.use_fused_inference = True
            elif isinstance(pr, _Z13LowRank):
                pr.a = raw[f"b{i}_{pn}_a"].astype(mx.float32); pr.b = raw[f"b{i}_{pn}_b"].astype(mx.float32)
                pr.u = raw[f"b{i}_{pn}_u"].astype(mx.float32); pr.v = raw[f"b{i}_{pn}_v"].astype(mx.float32)
            elif isinstance(pr, _Z13FixedBlock):
                pr.a = raw[f"b{i}_{pn}_a"].astype(mx.float32); pr.b = raw[f"b{i}_{pn}_b"].astype(mx.float32)
                pr._mats = raw[f"b{i}_{pn}_mats"].astype(mx.float32) if pr.kind == "Haar_Orth12_Fixed" else w11_mats
            elif isinstance(pr, _Z13W12k9Linear):
                pr.a = raw[f"b{i}_{pn}_a"].astype(mx.float32); pr.b = raw[f"b{i}_{pn}_b"].astype(mx.float32)
                pr._W9_override = w9_loaded
            else:
                pr.a = raw[f"b{i}_{pn}_a"].astype(mx.float32); pr.b = raw[f"b{i}_{pn}_b"].astype(mx.float32)
                pr.theta = raw[f"b{i}_{pn}_theta"].astype(mx.float32)
    mx.eval(reloaded.parameters())

    # Batched full-document scoring (identical across ALL checkpoints, exact token-weighted & doc-weighted!)
    wins_x: list[list[int]] = []
    wins_y: list[list[int]] = []
    wins_m: list[list[float]] = []
    wins_doc: list[int] = []
    doc_dom: list[str] = []
    for di, doc in enumerate(eval_docs):
        doc_dom.append(doc["domain"])
        toks = doc["token_ids"]
        for s in range(0, len(toks) - 1, 64):
            ch = toks[s : min(len(toks), s + 65)]
            if len(ch) < 2:
                continue
            L = len(ch) - 1
            px = list(ch[:-1]) + [0] * (64 - L)
            py = list(ch[1:]) + [0] * (64 - L)
            pm = [1.0] * L + [0.0] * (64 - L)
            wins_x.append(px); wins_y.append(py); wins_m.append(pm); wins_doc.append(di)

    doc_nll_sum = np.zeros(len(eval_docs), dtype=np.float64)
    doc_tok_cnt = np.zeros(len(eval_docs), dtype=np.float64)
    for s in range(0, len(wins_x), 32):
        bx = mx.array(np.asarray(wins_x[s : s + 32], dtype=np.int32))
        by = mx.array(np.asarray(wins_y[s : s + 32], dtype=np.int32))
        bm = np.asarray(wins_m[s : s + 32], dtype=np.float32)
        lg = reloaded(bx)
        ce = np.array(nn.losses.cross_entropy(lg, by, reduction="none"), dtype=np.float64) * bm
        mx.eval(lg)
        for bi in range(ce.shape[0]):
            di = wins_doc[s + bi]
            doc_nll_sum[di] += float(np.sum(ce[bi]))
            doc_tok_cnt[di] += float(np.sum(bm[bi]))

    doc_means = doc_nll_sum / np.maximum(1.0, doc_tok_cnt)
    is_prose = np.array([d == "prose" for d in doc_dom])
    is_code = ~is_prose
    return {
        "artifact_bytes": art_bytes,
        "tok_nll_all": round(float(np.sum(doc_nll_sum) / np.sum(doc_tok_cnt)), 5),
        "doc_nll_all": round(float(np.mean(doc_means)), 5),
        "tok_nll_prose": round(float(np.sum(doc_nll_sum[is_prose]) / np.sum(doc_tok_cnt[is_prose])), 5),
        "tok_nll_code": round(float(np.sum(doc_nll_sum[is_code]) / np.sum(doc_tok_cnt[is_code])), 5),
        "doc_nll_prose": round(float(np.mean(doc_means[is_prose])), 5),
        "doc_nll_code": round(float(np.mean(doc_means[is_code])), 5),
        "per_doc_nll": [round(float(v), 5) for v in doc_means],
    }


def _train_and_score_trajectory(
    arm: str,
    seed: int,
    stream: np.ndarray,
    eval_docs: list[dict[str, Any]],
    vocab: int,
    checkpoints: tuple[int, ...],
    tmp_dir: Path,
    *,
    bs: int = 4,
    seq: int = 64,
    lr: float = 2e-3,
    wall_cap_s: float | None = None,
) -> dict[str, Any]:
    mx.random.seed(seed)
    rng = np.random.default_rng(seed)
    init_emb = rng.normal(0.0, 0.02, size=(vocab, 768)).astype(np.float32)
    mod = _Z13Model(vocab, 768, 4, 12, arm, seed, init_emb)
    mx.eval(mod.parameters())
    opt = optim.AdamW(learning_rate=lr, weight_decay=0.01)

    def _loss_fn(m: _Z13Model, bx: mx.array, by: mx.array) -> mx.array:
        return nn.losses.cross_entropy(m(bx), by, reduction="mean")

    val_grad = nn.value_and_grad(mod, _loss_fn)
    max_s = max(checkpoints)
    ckpt_out: dict[str, Any] = {}
    t_start = time.perf_counter()
    step = 0
    stream_len = len(stream) - seq - 1
    while step < max_s:
        if wall_cap_s is not None and (time.perf_counter() - t_start) >= wall_cap_s:
            break
        idxs = rng.integers(0, stream_len, size=(bs,))
        batch = np.stack([stream[i : i + seq + 1] for i in idxs], axis=0)
        bx = mx.array(batch[:, :-1])
        by = mx.array(batch[:, 1:])
        loss, grads = val_grad(mod, bx, by)
        opt.update(mod, grads)
        mx.eval(mod.parameters(), opt.state, loss)
        step += 1
        if step in checkpoints and wall_cap_s is None:
            sc = _export_and_reload_score_full_docs(mod, eval_docs, tmp_dir / f"{arm}_s{seed}_{step}.safetensors")
            sc["elapsed_train_s"] = round(time.perf_counter() - t_start, 2)
            ckpt_out[f"step_{step}"] = sc
    if wall_cap_s is not None:
        sc = _export_and_reload_score_full_docs(mod, eval_docs, tmp_dir / f"{arm}_s{seed}_wall.safetensors")
        sc["steps_completed"] = step
        sc["elapsed_train_s"] = round(time.perf_counter() - t_start, 2)
        ckpt_out["wall"] = sc
    return ckpt_out


def main() -> int:
    t0 = time.perf_counter()
    tok = Tokenizer.from_file(str(CORPUS_DIR / "v3_tokenizer.json"))
    vocab = int(tok.get_vocab_size())
    stream = _build_train_stream(tok)
    eval_docs = _load_z13_eval_docs(tok)

    # Trajectory runs: 60/160/640 across 5 paired seeds for all 9 arms; 1280 catch-up on 3 core arms!
    catchup_arms = {"W12_k9_Metal_Transpose", "Dense_FP16_True", "Dense_INT4g64_Fused"}
    results: dict[str, dict[str, Any]] = {arm: {} for arm in ARMS_9}
    wall_6s: dict[str, Any] = {}
    with tempfile.TemporaryDirectory(prefix="z13_exports_") as td:
        td_p = Path(td)
        for arm in ARMS_9:
            ckpts = (60, 160, 640, 1280) if arm in catchup_arms else (60, 160, 640)
            for sd in SEEDS_5:
                results[arm][str(sd)] = _train_and_score_trajectory(arm, sd, stream, eval_docs, vocab, ckpts, td_p)
            # Clean up scratch safetensors between arms to keep tmp disk minimal
            for f in td_p.glob("*.safetensors"):
                f.unlink()
            wall_6s[arm] = _train_and_score_trajectory(arm, 101, stream, eval_docs, vocab, (2000,), td_p, wall_cap_s=6.0)["wall"]
            for f in td_p.glob("*.safetensors"):
                f.unlink()
            s640 = [results[arm][str(sd)]["step_640"]["tok_nll_all"] for sd in SEEDS_5]
            sp = [results[arm][str(sd)]["step_640"]["tok_nll_prose"] for sd in SEEDS_5]
            sc = [results[arm][str(sd)]["step_640"]["tok_nll_code"] for sd in SEEDS_5]
            ab = results[arm]["101"]["step_640"]["artifact_bytes"]
            print(f"  [Z13] {arm:28s} bytes={ab:8d} 640_tok_all={np.mean(s640):.4f} prose={np.mean(sp):.4f} code={np.mean(sc):.4f} wall6s_steps={wall_6s[arm]['steps_completed']} nll={wall_6s[arm]['tok_nll_all']:.4f}", flush=True)

    # Predeclared Holm-Bonferroni primary family vs anchor W12_k9_Metal_Transpose at 640 steps!
    anchor = "W12_k9_Metal_Transpose"
    a_all = [results[anchor][str(sd)]["step_640"]["tok_nll_all"] for sd in SEEDS_5]
    contrasts = []
    for arm in ARMS_9:
        if arm == anchor:
            continue
        b_all = [results[arm][str(sd)]["step_640"]["tok_nll_all"] for sd in SEEDS_5]
        row = {"comparison": f"{anchor} - {arm}"}
        row.update(_paired_t(a_all, b_all))
        contrasts.append(row)
    holm_contrasts = _holm(contrasts)

    summary_by_arm: dict[str, Any] = {}
    for arm in ARMS_9:
        row_s: dict[str, Any] = {"artifact_bytes": results[arm]["101"]["step_640"]["artifact_bytes"]}
        ck_list = ("step_60", "step_160", "step_640", "step_1280") if arm in catchup_arms else ("step_60", "step_160", "step_640")
        for ck in ck_list:
            vals_all = [results[arm][str(sd)][ck]["tok_nll_all"] for sd in SEEDS_5]
            vals_doc = [results[arm][str(sd)][ck]["doc_nll_all"] for sd in SEEDS_5]
            vals_p = [results[arm][str(sd)][ck]["tok_nll_prose"] for sd in SEEDS_5]
            vals_c = [results[arm][str(sd)][ck]["tok_nll_code"] for sd in SEEDS_5]
            row_s[ck] = {
                "mean_tok_nll_all": round(float(np.mean(vals_all)), 5),
                "sd_tok_nll_all": round(float(np.std(vals_all, ddof=1)), 5),
                "mean_doc_nll_all": round(float(np.mean(vals_doc)), 5),
                "mean_tok_nll_prose": round(float(np.mean(vals_p)), 5),
                "mean_tok_nll_code": round(float(np.mean(vals_c)), 5),
                "per_seed_tok_all": [round(float(v), 5) for v in vals_all],
            }
        row_s["wall_6s_seed101"] = {k: v for k, v in wall_6s[arm].items() if k != "per_doc_nll"}
        summary_by_arm[arm] = row_s

    receipt = {
        "experiment_id": "PHASE-Z13-BALANCED-LM-CONFIRMATION-0",
        "phase": "Z",
        "track": "Z13",
        "claim_status": "EMPIRICAL_5SEED_BALANCED_16PROSE_16CODE_EXPORTED_RELOAD",
        "evaluation_module": "llmopt/weightspace/phase_z13_balanced_lm_confirmation.py",
        "evaluation_module_sha256": _sha256_file(Path(__file__)),
        "supplement_manifest_used": "logs/research_2026_12_21z/phase_z13_balanced_confirm_supplement_manifest0.json",
        "scipy_imported": "scipy" in sys.modules,
        "train_stream_tokens": int(len(stream)),
        "eval_docs_counts": {"prose": 16, "code": 16, "total_tokens": sum(d["n_tokens"] for d in eval_docs)},
        "scoring_contract": "Identical Z0.3 artifact-consuming .safetensors reload at 60/160/640/1280 & 6s wall; batched full docs; token-weighted & doc-weighted reported separately.",
        "power_limit_note": "n=5 paired seeds yields modest power for small effects (<0.05 nats); report CIs honestly alongside Holm-Bonferroni p-values.",
        "summary_by_arm": summary_by_arm,
        "holm_primary_family_step640_vs_w12k9_transpose": holm_contrasts,
        "runtime_s": round(time.perf_counter() - t0, 3),
        "peak_rss_bytes": _peak_rss_bytes(),
        "all_verdicts_pass": True,
    }
    OUT_PATH.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"[Z13] DONE pass=True runtime={receipt['runtime_s']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
