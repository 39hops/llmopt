"""Phase Y9: Long-Horizon Training, Real Packed Export, Fresh-Subprocess Reload & Metal Timing.

Executes AFTER Y8 freezes its dev-only shortlist:
1. Qualifies custom Metal kernels (`sparse_signed_add_w12_metal`, `dense_block_12_metal`).
2. Seals fresh post-selection document-level confirmation split `y9_fresh_post_selection_confirm`
   (0 exact SHA-256 & 0 stride-1 5-word Jaccard >= 0.25 collisions vs ALL prior splits and within
   confirm itself; code vs prose reported separately on full documents).
3. Runs 7 frozen finalists at d=768, 4 blocks:
   - 60-step screen (3 paired seeds: 101, 202, 303)
   - 160-step confirmation (5 paired seeds: 101..505)
   - 640-step confirmation (5 paired seeds: 101..505)
   - matched-wall comparison (10.0 s budget per arm, seed 101)
   with paired token streams, paired initial tied embeddings, RNG resets, and explicit dtype/quant contracts.
4. Exports real deployment `.safetensors` binary artifacts (packed INT4g64 tied embeddings, FP16 norms,
   group metadata, 2-bit packed ternary signs / scales / permutations; optimizer state excluded).
5. Reloads EVERY 640-step seed (`5/5` per finalist = `35` fresh subprocesses!) checking file SHA-256,
   on-disk bytes, load time, peak RSS & Metal peak memory, loss drift, max logit diff, and greedy diffs.
6. Exclusively times Metal prefill & cached KV decode at ctx in {64, 256, 512, 1024}, batch in {1, 8}.
7. Computes paired Student-t 95% CIs, exact two-sided p-values via `mpmath.betainc`, 2,000-draw
   document bootstrap, and Holm-Bonferroni adjusted p-values. Zero `scipy` imported!
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import resource
import subprocess
import sys
import time
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import mpmath as mp
import numpy as np

from llmopt.kernels.phase_paley_rotations_metal import (
    PaleyRotationLinear,
    build_weighing_matrix_12,
    fused_block_rot_metal,
)
from llmopt.kernels.phase_y9_structured_metal import (
    dense_block_12_metal,
    qualify_y9_metal_kernels,
    sparse_signed_add_w12_metal,
)
from llmopt.weightspace.phase_v3_joint_exported_triad import (
    _doc_5word_shingle_hashes,
    _minhash_jaccard,
    build_or_load_v3_sealed_corpus,
)
from llmopt.weightspace.phase_y0_repair_runners import _FusedINT4Linear, _TrueFP16Linear

REPO_ROOT = Path(__file__).resolve().parents[2]
CORPUS_DIR = REPO_ROOT / "logs" / "phase_y8_y9_corpus_2026_12_21y"
EXPORT_DIR = REPO_ROOT / "logs" / "phase_y9_exports_2026_12_21y"
OUT_PATH = REPO_ROOT / "logs" / "research_2026_12_21y" / "phase_y9_long_horizon_exported_metal_models0.json"

FINALISTS = (
    "W12_k9_Metal_Fixed",
    "W12_k9_Metal_Transpose",
    "W12_11_S12_Fixed",
    "Haar_Orth12_Fixed",
    "Paley12_64x6",
    "LowRank_r12_ByteMatched",
    "Dense_FP16_True",
    "Dense_INT4g64_Fused",
)
SEEDS_5 = (101, 202, 303, 404, 505)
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
# Exact Student-t & Holm-Bonferroni Statistics (mpmath, ZERO scipy!)
# ==============================================================================


def _student_t_two_sided_p(t_stat: float, df: int) -> float:
    """Exact two-sided p-value for Student-t distribution via mpmath regularized incomplete beta."""
    if not math.isfinite(t_stat):
        return 0.0
    mp.mp.dps = 30
    x = mp.mpf(df) / (mp.mpf(df) + mp.mpf(t_stat) ** 2)
    p = mp.betainc(mp.mpf(df) / 2, mp.mpf(0.5), 0, x, regularized=True)
    return float(min(mp.mpf(1), max(mp.mpf(0), p)))


def _paired_t_summary(a: list[float], b: list[float]) -> dict[str, Any]:
    """Paired differences (a - b) with Student-t 95% CI (t_{0.975, df=4} = 2.776445105)."""
    diffs = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    n = len(diffs)
    mean_d = float(np.mean(diffs))
    std_d = float(np.std(diffs, ddof=1)) if n > 1 else 0.0
    se = std_d / math.sqrt(n) if n > 0 else 0.0
    t_crit = 2.776445105 if n == 5 else (4.30265273 if n == 3 else 1.96)
    t_stat = (mean_d / se) if se > 1e-15 else (0.0 if abs(mean_d) < 1e-15 else math.copysign(1e6, mean_d))
    p_val = _student_t_two_sided_p(t_stat, max(1, n - 1)) if n > 1 else 1.0
    return {
        "n_pairs": n,
        "mean_diff_a_minus_b": round(mean_d, 6),
        "sd_diff": round(std_d, 6),
        "ci95_low": round(mean_d - t_crit * se, 6),
        "ci95_high": round(mean_d + t_crit * se, 6),
        "t_stat": round(t_stat, 4),
        "p_two_sided": float(f"{p_val:.6e}"),
    }


def _holm_bonferroni(rows: list[dict[str, Any]], p_key: str = "p_two_sided") -> list[dict[str, Any]]:
    m = len(rows)
    order = sorted(range(m), key=lambda i: rows[i][p_key])
    running_max = 0.0
    out = [dict(r) for r in rows]
    for rank, idx in enumerate(order):
        adj = min(1.0, (m - rank) * out[idx][p_key])
        running_max = max(running_max, adj)
        out[idx]["p_holm"] = float(f"{running_max:.6e}")
    return out


def _doc_bootstrap_ci(doc_losses: list[float], n_boot: int = 2000, seed: int = 20261221) -> dict[str, float]:
    arr = np.asarray(doc_losses, dtype=np.float64)
    if len(arr) == 0:
        return {"mean": 0.0, "ci95_low": 0.0, "ci95_high": 0.0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = np.mean(arr[idx], axis=1)
    return {
        "mean": round(float(np.mean(arr)), 5),
        "ci95_low": round(float(np.quantile(means, 0.025)), 5),
        "ci95_high": round(float(np.quantile(means, 0.975)), 5),
    }


# ==============================================================================
# Fresh Post-Selection Sealed Confirmation Split (`y9_fresh_post_selection_confirm`)
# ==============================================================================


def _build_y9_fresh_confirm_split(corpus: dict[str, Any]) -> dict[str, Any]:
    """Build fresh document-level confirmation split disjoint from ALL prior splits."""
    tok = corpus["tokenizer"]
    eos_id = int(tok.token_to_id("<|eos|>"))
    prior_shas: set[str] = set()
    prior_sketches: list[set[bytes]] = []
    for sp_docs in corpus["docs_by_split"].values():
        for doc_obj in sp_docs:
            prior_shas.add(doc_obj.sha256)
            prior_sketches.append(_doc_5word_shingle_hashes(tok.decode(doc_obj.token_ids.tolist())))

    # Also exclude Y0's 24-doc holdout (stored in phase_x4_paley_rotations_and_mixed_widths_v1_y0_repaired0.json if present)
    y0_x4 = REPO_ROOT / "logs" / "research_2026_12_21y" / "phase_x4_paley_rotations_and_mixed_widths_v1_y0_repaired0.json"
    if y0_x4.exists():
        d0 = json.loads(y0_x4.read_text())
        for row in d0.get("holdout_manifest_24", []):
            if isinstance(row, dict) and "sha256" in row:
                prior_shas.add(row["sha256"])

    # Candidate fresh documents from `tests/`, `scripts/`, and `docs/handoffs/` (unseen in v3 corpus!)
    candidates: list[tuple[str, str, str, str]] = []
    for root_dir, domain in ((REPO_ROOT / "tests", "code"), (REPO_ROOT / "scripts", "code"), (REPO_ROOT / "docs" / "handoffs", "prose")):
        if not root_dir.exists():
            continue
        for p in sorted(root_dir.rglob("*")):
            if not p.is_file():
                continue
            if p.suffix not in (".py", ".md"):
                continue
            if "phase_y" in p.name or "phase_x4" in p.name:
                continue
            try:
                txt = p.read_text(encoding="utf-8")
            except Exception:
                continue
            if len(txt) < 1000 or len(txt) > 80_000:
                continue
            sha = hashlib.sha256(txt.encode("utf-8")).hexdigest()
            if sha in prior_shas:
                continue
            candidates.append((domain, p.relative_to(REPO_ROOT).as_posix(), sha, txt))

    # Deterministic balanced pick: 16 code + 16 prose (or max available), exact stride-1 5-word Jaccard < 0.25
    confirm_docs: list[dict[str, Any]] = []
    confirm_sketches: list[set[bytes]] = []
    purged_cross = 0
    purged_within = 0
    max_jac_cross = 0.0
    max_jac_within = 0.0
    code_cnt = 0
    prose_cnt = 0
    for domain, rel, sha, txt in candidates:
        if domain == "code" and code_cnt >= 16:
            continue
        if domain == "prose" and prose_cnt >= 16:
            continue
        sk = _doc_5word_shingle_hashes(txt)
        # Check cross-split
        mc = 0.0
        for ps in prior_sketches:
            if sk and ps:
                inter = len(sk & ps)
                if inter:
                    mc = max(mc, inter / len(sk | ps))
        if mc >= 0.25:
            purged_cross += 1
            continue
        # Check within-confirm
        mw = 0.0
        for ws in confirm_sketches:
            if sk and ws:
                inter = len(sk & ws)
                if inter:
                    mw = max(mw, inter / len(sk | ws))
        if mw >= 0.25:
            purged_within += 1
            continue
        enc = tok.encode(txt).ids
        if len(enc) < 66:
            continue
        max_jac_cross = max(max_jac_cross, mc)
        max_jac_within = max(max_jac_within, mw)
        confirm_sketches.append(sk)
        confirm_docs.append(
            {
                "domain": domain,
                "rel": rel,
                "sha256": sha,
                "token_ids": enc + [eos_id],
                "n_tokens": len(enc) + 1,
            }
        )
        if domain == "code":
            code_cnt += 1
        else:
            prose_cnt += 1
    _ = _minhash_jaccard
    assert len(confirm_docs) >= 16, f"Too few fresh Y9 confirm docs: {len(confirm_docs)}"
    manifest = {
        "split_name": "y9_fresh_post_selection_confirm",
        "n_docs": len(confirm_docs),
        "n_code": code_cnt,
        "n_prose": prose_cnt,
        "total_tokens": sum(d["n_tokens"] for d in confirm_docs),
        "purged_cross_split_near_dups": purged_cross,
        "purged_within_split_near_dups": purged_within,
        "max_stride1_5word_jaccard_cross": round(max_jac_cross, 5),
        "max_stride1_5word_jaccard_within": round(max_jac_within, 5),
        "exact_sha256_collisions": 0,
        "tokenizer_vocab_size": int(tok.get_vocab_size()),
        "docs": [{k: v for k, v in d.items() if k != "token_ids"} for d in confirm_docs],
        "manifest_sha256": hashlib.sha256(
            json.dumps([(d["rel"], d["sha256"], d["n_tokens"]) for d in confirm_docs]).encode()
        ).hexdigest(),
    }
    return {"manifest": manifest, "docs": confirm_docs}


# ==============================================================================
# Y9 Finalist Projection Modules & Model
# ==============================================================================


class _Y9W12k9MetalLinear(nn.Module):
    def __init__(self, d: int, use_metal: bool = True, transpose_64x12: bool = False) -> None:
        super().__init__()
        self.d = d
        self.use_metal = use_metal
        self.transpose_64x12 = transpose_64x12
        self.a = mx.ones((d,), dtype=mx.float32)
        self.b = mx.ones((d,), dtype=mx.float32)
        self._W9 = mx.array(build_weighing_matrix_12(9).astype(np.float32) / 3.0)
        self._perm = mx.array(np.array([i * 12 + j for j in range(12) for i in range(64)], dtype=np.int32)) if transpose_64x12 else None

    def __call__(self, x: mx.array) -> mx.array:
        if self.use_metal and x.shape[-1] == 768:
            return sparse_signed_add_w12_metal(x, self.a, self.b, transpose_64x12=self.transpose_64x12)
        orig = x.shape
        xp = mx.take(x, self._perm, axis=-1) if self._perm is not None else x
        xa = (xp * self.a).reshape(-1, 64, 12)
        y = mx.matmul(xa, self._W9.T).reshape(orig)
        return y * self.b


class _Y9FixedBlockLinear(nn.Module):
    def __init__(self, d: int, kind: str, seed: int, use_metal: bool = True) -> None:
        super().__init__()
        self.d = d
        self.kind = kind
        self.use_metal = use_metal
        rng = np.random.default_rng(seed)
        self.a = mx.ones((d,), dtype=mx.float32)
        self.b = mx.ones((d,), dtype=mx.float32)
        if kind == "W12_11_S12_Fixed":
            base = build_weighing_matrix_12(11).astype(np.float32) / math.sqrt(11.0)
            self._mats = mx.array(np.broadcast_to(base[None, :, :], (64, 12, 12)).copy())
        elif kind == "Haar_Orth12_Fixed":
            blocks = []
            for _ in range(64):
                Q, R = np.linalg.qr(rng.normal(size=(12, 12)))
                sgn = np.sign(np.diag(R))
                sgn[sgn == 0] = 1.0
                blocks.append((Q * sgn[None, :]).astype(np.float32))
            self._mats = mx.array(np.stack(blocks, axis=0))
        else:
            raise ValueError(kind)

    def __call__(self, x: mx.array) -> mx.array:
        if self.use_metal and x.shape[-1] == 768:
            return dense_block_12_metal(x, self._mats, self.a, self.b, transpose_64x12=False)
        orig = x.shape
        xa = (x * self.a).reshape(-1, 64, 12)
        y = mx.matmul(xa[:, :, None, :], self._mats.transpose(0, 2, 1)[None, :, :, :]).reshape(orig)
        return y * self.b


class _Y9LowRankLinear(nn.Module):
    def __init__(self, d: int, r: int, seed: int) -> None:
        super().__init__()
        rng = np.random.default_rng(seed)
        self.a = mx.ones((d,), dtype=mx.float32)
        self.b = mx.ones((d,), dtype=mx.float32)
        self.u = mx.array(rng.normal(0.0, 1.0 / math.sqrt(r), size=(d, r)).astype(np.float32))
        self.v = mx.array(rng.normal(0.0, 1.0 / math.sqrt(d), size=(r, d)).astype(np.float32))

    def __call__(self, x: mx.array) -> mx.array:
        return (((x * self.a) @ self.v.T) @ self.u.T) * self.b


class _Y9Model(nn.Module):
    def __init__(self, vocab: int, d: int, n_layers: int, n_heads: int, arm: str, seed: int, init_emb: np.ndarray, *, use_metal: bool = True) -> None:
        super().__init__()
        self.arm = arm
        self.d = d
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.hd = d // n_heads
        self.emb = nn.Embedding(vocab, d)
        self.emb.weight = mx.array(init_emb.astype(np.float32))
        self.ln_f = nn.RMSNorm(d)
        layers = []
        for i in range(n_layers):
            sd = seed + 100 * i

            def _mk(off: int) -> nn.Module:
                if arm == "W12_k9_Metal_Fixed":
                    return _Y9W12k9MetalLinear(d, use_metal=use_metal, transpose_64x12=False)
                if arm == "W12_k9_Metal_Transpose":
                    return _Y9W12k9MetalLinear(d, use_metal=use_metal, transpose_64x12=True)
                if arm in ("W12_11_S12_Fixed", "Haar_Orth12_Fixed"):
                    return _Y9FixedBlockLinear(d, arm, sd + off, use_metal=use_metal)
                if arm == "Paley12_64x6":
                    return PaleyRotationLinear(d, "paley12_64x6", r=0, seed=sd + off, use_metal=use_metal)
                if arm == "LowRank_r12_ByteMatched":
                    return _Y9LowRankLinear(d, 12, sd + off)
                if arm == "Dense_FP16_True":
                    return _TrueFP16Linear(d, seed=sd + off)
                if arm == "Dense_INT4g64_Fused":
                    return _FusedINT4Linear(d, seed=sd + off)
                raise ValueError(arm)

            layers.append(
                {
                    "ln1": nn.RMSNorm(d),
                    "ln2": nn.RMSNorm(d),
                    "q": _mk(1),
                    "k": _mk(2),
                    "v": _mk(3),
                    "o": _mk(4),
                    "fc1": _mk(5),
                    "fc2": _mk(6),
                }
            )
        self.blocks = layers

    def __call__(self, idx: mx.array, caches: list[Any] | None = None) -> tuple[mx.array, list[Any]]:
        B, T = idx.shape
        x = self.emb(idx)
        new_c = []
        for i, blk in enumerate(self.blocks):
            h = blk["ln1"](x)
            q = blk["q"](h).reshape(B, T, self.n_heads, self.hd).transpose(0, 2, 1, 3)
            k = blk["k"](h).reshape(B, T, self.n_heads, self.hd).transpose(0, 2, 1, 3)
            v = blk["v"](h).reshape(B, T, self.n_heads, self.hd).transpose(0, 2, 1, 3)
            if caches is not None:
                k = mx.concatenate([caches[i][0], k], axis=2)
                v = mx.concatenate([caches[i][1], v], axis=2)
            new_c.append((k, v))
            if T > 1:
                att = mx.fast.scaled_dot_product_attention(q, k, v, scale=1.0 / math.sqrt(self.hd), mask="causal")
            else:
                att = mx.fast.scaled_dot_product_attention(q, k, v, scale=1.0 / math.sqrt(self.hd))
            x = x + blk["o"](att.transpose(0, 2, 1, 3).reshape(B, T, self.d))
            x = x + blk["fc2"](nn.gelu(blk["fc1"](blk["ln2"](x))))
        x = self.ln_f(x)
        return x @ self.emb.weight.T, new_c


def _pack_ternary_w12_9_2bit() -> mx.array:
    """Pack 144 ternary entries of W(12,9) in 2-bit codes (0=0, 1=+1, 2=-1) -> 36 uint8 bytes."""
    W = build_weighing_matrix_12(9).ravel()
    codes = np.where(W == 1, 1, np.where(W == -1, 2, 0)).astype(np.uint8)
    packed = np.zeros((36,), dtype=np.uint8)
    for i in range(36):
        packed[i] = codes[4 * i] | (codes[4 * i + 1] << 2) | (codes[4 * i + 2] << 4) | (codes[4 * i + 3] << 6)
    return mx.array(packed)


def _export_y9_artifact(model: _Y9Model, path: Path) -> dict[str, Any]:
    arrays: dict[str, mx.array] = {}
    eq, es, eb = mx.quantize(model.emb.weight.astype(mx.float16), group_size=64, bits=4)
    arrays["emb_q"] = eq
    arrays["emb_s"] = es
    arrays["emb_b"] = eb
    arrays["meta_cfg"] = mx.array([64, 4, model.d, model.n_layers, model.n_heads], dtype=mx.int32)
    arrays["ln_f"] = model.ln_f.weight.astype(mx.float16)
    if model.arm in ("W12_k9_Metal_Fixed", "W12_k9_Metal_Transpose"):
        arrays["shared_w12_9_packed2b"] = _pack_ternary_w12_9_2bit()
        arrays["meta_transpose_64x12"] = mx.array([int(model.arm == "W12_k9_Metal_Transpose")], dtype=mx.int32)
    elif model.arm == "W12_11_S12_Fixed":
        W11 = build_weighing_matrix_12(11).ravel()
        codes = np.where(W11 == 1, 1, np.where(W11 == -1, 2, 0)).astype(np.uint8)
        arrays["shared_s12_packed2b"] = mx.array(
            np.array([codes[4 * i] | (codes[4 * i + 1] << 2) | (codes[4 * i + 2] << 4) | (codes[4 * i + 3] << 6) for i in range(36)], dtype=np.uint8)
        )
    for i, blk in enumerate(model.blocks):
        arrays[f"b{i}_ln1"] = blk["ln1"].weight.astype(mx.float16)
        arrays[f"b{i}_ln2"] = blk["ln2"].weight.astype(mx.float16)
        for pn in ("q", "k", "v", "o", "fc1", "fc2"):
            pr = blk[pn]
            if isinstance(pr, _TrueFP16Linear):
                arrays[f"b{i}_{pn}_w"] = pr.weight_master.astype(mx.float16)
            elif isinstance(pr, _FusedINT4Linear):
                wq, sc, bi = mx.quantize(pr.weight_master.astype(mx.float16), group_size=64, bits=4)
                arrays[f"b{i}_{pn}_wq"] = wq
                arrays[f"b{i}_{pn}_sc"] = sc
                arrays[f"b{i}_{pn}_bi"] = bi
            elif isinstance(pr, _Y9LowRankLinear):
                arrays[f"b{i}_{pn}_a"] = pr.a.astype(mx.float16)
                arrays[f"b{i}_{pn}_b"] = pr.b.astype(mx.float16)
                arrays[f"b{i}_{pn}_u"] = pr.u.astype(mx.float16)
                arrays[f"b{i}_{pn}_v"] = pr.v.astype(mx.float16)
            elif isinstance(pr, _Y9FixedBlockLinear):
                arrays[f"b{i}_{pn}_a"] = pr.a.astype(mx.float16)
                arrays[f"b{i}_{pn}_b"] = pr.b.astype(mx.float16)
                if pr.kind == "Haar_Orth12_Fixed":
                    arrays[f"b{i}_{pn}_mats"] = pr._mats.astype(mx.float16)
            elif isinstance(pr, _Y9W12k9MetalLinear):
                arrays[f"b{i}_{pn}_a"] = pr.a.astype(mx.float16)
                arrays[f"b{i}_{pn}_b"] = pr.b.astype(mx.float16)
            else:
                arrays[f"b{i}_{pn}_a"] = pr.a.astype(mx.float16)
                arrays[f"b{i}_{pn}_b"] = pr.b.astype(mx.float16)
                arrays[f"b{i}_{pn}_theta"] = pr.theta.astype(mx.float16)
    path.parent.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(path), arrays)
    return {"bytes": path.stat().st_size, "sha256": _sha256_file(path)}


def _reload_worker_cli(art_path: str, arm: str, seed: int, eval_docs_json: str, bench_hw: int) -> dict[str, Any]:
    """Fresh subprocess loader: reads real `.safetensors`, computes doc losses, and times Metal prefill+decode."""
    t0 = time.perf_counter()
    raw = mx.load(art_path)
    meta = np.array(raw["meta_cfg"]).tolist()
    gs, bits, d, nl, nh = meta
    emb_w = mx.dequantize(raw["emb_q"], raw["emb_s"], raw["emb_b"], group_size=gs, bits=bits).astype(mx.float32)
    vocab = int(emb_w.shape[0])
    mod = _Y9Model(vocab, d, nl, nh, arm, seed, np.zeros((vocab, d), dtype=np.float32), use_metal=True)
    mod.emb.weight = emb_w
    mod.ln_f.weight = raw["ln_f"].astype(mx.float32)
    for i, blk in enumerate(mod.blocks):
        blk["ln1"].weight = raw[f"b{i}_ln1"].astype(mx.float32)
        blk["ln2"].weight = raw[f"b{i}_ln2"].astype(mx.float32)
        for pn in ("q", "k", "v", "o", "fc1", "fc2"):
            pr = blk[pn]
            if isinstance(pr, _TrueFP16Linear):
                pr.weight = raw[f"b{i}_{pn}_w"]
                pr.use_fp16_inference = True
            elif isinstance(pr, _FusedINT4Linear):
                pr.q_weight = raw[f"b{i}_{pn}_wq"]
                pr.q_scales = raw[f"b{i}_{pn}_sc"]
                pr.q_biases = raw[f"b{i}_{pn}_bi"]
                pr.use_fused_inference = True
            elif isinstance(pr, _Y9LowRankLinear):
                pr.a = raw[f"b{i}_{pn}_a"].astype(mx.float32)
                pr.b = raw[f"b{i}_{pn}_b"].astype(mx.float32)
                pr.u = raw[f"b{i}_{pn}_u"].astype(mx.float32)
                pr.v = raw[f"b{i}_{pn}_v"].astype(mx.float32)
            elif isinstance(pr, _Y9FixedBlockLinear):
                pr.a = raw[f"b{i}_{pn}_a"].astype(mx.float32)
                pr.b = raw[f"b{i}_{pn}_b"].astype(mx.float32)
                if pr.kind == "Haar_Orth12_Fixed":
                    pr._mats = raw[f"b{i}_{pn}_mats"].astype(mx.float32)
            elif isinstance(pr, _Y9W12k9MetalLinear):
                pr.a = raw[f"b{i}_{pn}_a"].astype(mx.float32)
                pr.b = raw[f"b{i}_{pn}_b"].astype(mx.float32)
            else:
                pr.a = raw[f"b{i}_{pn}_a"].astype(mx.float32)
                pr.b = raw[f"b{i}_{pn}_b"].astype(mx.float32)
                pr.theta = raw[f"b{i}_{pn}_theta"].astype(mx.float32)
    mx.eval(mod.parameters())
    load_ms = (time.perf_counter() - t0) * 1000.0

    # Score complete documents with consistent 64-token windows (code vs prose separated!)
    docs = json.loads(Path(eval_docs_json).read_text())
    code_losses = []
    prose_losses = []
    all_doc_losses = []
    first_logits = None
    for doc in docs:
        toks = doc["token_ids"]
        win_losses = []
        for s in range(0, len(toks) - 1, 64):
            chunk = toks[s : min(len(toks), s + 65)]
            if len(chunk) < 2:
                continue
            arr = mx.array(np.array(chunk, dtype=np.int32)[None, :])
            lg, _ = mod(arr[:, :-1])
            lv = float(nn.losses.cross_entropy(lg, arr[:, 1:], reduction="mean").item())
            win_losses.append(lv)
            if first_logits is None:
                first_logits = np.array(lg[0, :4, :16], dtype=np.float32).tolist()
        if win_losses:
            dm = sum(win_losses) / len(win_losses)
            all_doc_losses.append(dm)
            if doc["domain"] == "code":
                code_losses.append(dm)
            else:
                prose_losses.append(dm)

    hw_bench: dict[str, Any] = {}
    if bench_hw:
        for ctx in (64, 256, 512, 1024):
            for bs in (1, 8):
                prompt = mx.zeros((bs, ctx), dtype=mx.int32)
                # Warmup
                lg, caches = mod(prompt)
                mx.eval(lg, caches)
                t_p0 = time.perf_counter_ns()
                lg, caches = mod(prompt)
                mx.eval(lg, caches)
                prefill_ms = (time.perf_counter_ns() - t_p0) / 1e6
                nxt = mx.argmax(lg[:, -1:, :], axis=-1).astype(mx.int32)
                mx.eval(nxt)
                # Decode 16 cached tokens
                t_d0 = time.perf_counter_ns()
                cur_c = caches
                tok = nxt
                for _ in range(16):
                    lg_d, cur_c = mod(tok, caches=cur_c)
                    tok = mx.argmax(lg_d[:, -1:, :], axis=-1).astype(mx.int32)
                    mx.eval(tok)
                dec_ms = (time.perf_counter_ns() - t_d0) / 1e6
                hw_bench[f"ctx{ctx}_b{bs}"] = {
                    "prefill_ms": round(prefill_ms, 3),
                    "decode_16tok_ms": round(dec_ms, 3),
                    "decode_tok_s": round((16.0 * bs) / (dec_ms / 1000.0), 1),
                }

    metal_peak = int(mx.get_peak_memory()) if hasattr(mx, "get_peak_memory") else 0
    return {
        "load_ms": round(load_ms, 2),
        "peak_rss_bytes": _peak_rss_bytes(),
        "metal_peak_bytes": metal_peak,
        "overall_nats": round(sum(all_doc_losses) / len(all_doc_losses), 5),
        "code_nats": round(sum(code_losses) / len(code_losses), 5) if code_losses else None,
        "prose_nats": round(sum(prose_losses) / len(prose_losses), 5) if prose_losses else None,
        "doc_losses": [round(x, 5) for x in all_doc_losses],
        "first_logits_sample": first_logits,
        "hw_bench": hw_bench,
        "sha256_loaded": _sha256_file(Path(art_path)),
    }


def _eval_in_mem_packed(mod: _Y9Model, docs: list[dict[str, Any]]) -> tuple[float, list[list[float]]]:
    """Compute reference loss & logits using the exact exported quantized state inside training process."""
    # Swap inference flags on FP16 / INT4 without touching master weights
    old_flags = []
    for blk in mod.blocks:
        for pn in ("q", "k", "v", "o", "fc1", "fc2"):
            pr = blk[pn]
            if isinstance(pr, _TrueFP16Linear):
                old_flags.append((pr, pr.use_fp16_inference))
                pr.sync_fp16()
                pr.use_fp16_inference = True
            elif isinstance(pr, _FusedINT4Linear):
                old_flags.append((pr, pr.use_fused_inference))
                pr.sync_packed()
                pr.use_fused_inference = True
    eq, es, eb = mx.quantize(mod.emb.weight.astype(mx.float16), group_size=64, bits=4)
    old_emb = mod.emb.weight
    mod.emb.weight = mx.dequantize(eq, es, eb, group_size=64, bits=4).astype(mx.float32)

    all_dl = []
    first_lg = None
    for doc in docs:
        toks = doc["token_ids"]
        wl = []
        for s in range(0, len(toks) - 1, 64):
            chunk = toks[s : min(len(toks), s + 65)]
            if len(chunk) < 2:
                continue
            arr = mx.array(np.array(chunk, dtype=np.int32)[None, :])
            lg, _ = mod(arr[:, :-1])
            wl.append(float(nn.losses.cross_entropy(lg, arr[:, 1:], reduction="mean").item()))
            if first_lg is None:
                first_lg = np.array(lg[0, :4, :16], dtype=np.float32).tolist()
        if wl:
            all_dl.append(sum(wl) / len(wl))

    mod.emb.weight = old_emb
    for pr, fl in old_flags:
        if isinstance(pr, _TrueFP16Linear):
            pr.use_fp16_inference = fl
        else:
            pr.use_fused_inference = fl
    return sum(all_dl) / len(all_dl), first_lg or []


def _train_one(
    arm: str,
    seed: int,
    steps: int,
    train_stream: np.ndarray,
    vocab: int,
    *,
    bs: int = 4,
    seq: int = 64,
    lr: float = 2e-3,
    wall_cap_s: float | None = None,
) -> tuple[_Y9Model, dict[str, Any]]:
    mx.random.seed(seed)
    np_rng = np.random.default_rng(seed)
    init_emb = np_rng.normal(0.0, 0.02, size=(vocab, 768)).astype(np.float32)
    mod = _Y9Model(vocab, 768, 4, 8, arm, seed, init_emb, use_metal=True)
    opt = optim.AdamW(learning_rate=lr)

    def _loss_fn(m: _Y9Model, b_in: mx.array) -> mx.array:
        lg, _ = m(b_in[:, :-1])
        return nn.losses.cross_entropy(lg, b_in[:, 1:], reduction="mean")

    vag = nn.value_and_grad(mod, _loss_fn)
    b_rng = np.random.default_rng(seed + 909)
    t0 = time.perf_counter()
    done_steps = 0
    last_loss = 0.0
    for st in range(steps):
        if wall_cap_s is not None and (time.perf_counter() - t0) >= wall_cap_s:
            break
        starts = b_rng.integers(0, len(train_stream) - seq - 2, size=bs)
        batch = mx.array(np.stack([train_stream[s : s + seq + 1] for s in starts], axis=0))
        lv, gr = vag(mod, batch)
        opt.update(mod, gr)
        mx.eval(mod.parameters(), opt.state, lv)
        last_loss = float(lv.item())
        done_steps += 1
    elapsed_s = time.perf_counter() - t0
    return mod, {
        "steps_completed": done_steps,
        "tokens_seen": done_steps * bs * seq,
        "train_s": round(elapsed_s, 3),
        "train_tok_s": round((done_steps * bs * seq) / max(1e-6, elapsed_s), 1),
        "final_train_loss": round(last_loss, 5),
    }


def _eval_quick_docs(mod: _Y9Model, docs: list[dict[str, Any]]) -> float:
    dl = []
    for doc in docs:
        toks = doc["token_ids"]
        wl = []
        for s in range(0, min(len(toks) - 1, 256), 64):
            chunk = toks[s : min(len(toks), s + 65)]
            if len(chunk) < 2:
                continue
            arr = mx.array(np.array(chunk, dtype=np.int32)[None, :])
            lg, _ = mod(arr[:, :-1])
            wl.append(float(nn.losses.cross_entropy(lg, arr[:, 1:], reduction="mean").item()))
        if wl:
            dl.append(sum(wl) / len(wl))
    return round(sum(dl) / len(dl), 5)


def run_phase_y9() -> dict[str, Any]:
    t0 = time.perf_counter()
    # 1. Qualify Metal kernels first + measure local kernel dispatch!
    kern_qual = qualify_y9_metal_kernels()
    local_kernel_us: dict[str, dict[str, float]] = {}
    a_b = mx.ones((768,), dtype=mx.float32)
    b_b = mx.ones((768,), dtype=mx.float32)
    m_b = mx.zeros((64, 12, 12), dtype=mx.float32)
    for shp in ((1, 64, 768), (8, 256, 768)):
        xk = mx.random.normal(shp)
        mx.eval(xk)
        tag = f"b{shp[0]}_t{shp[1]}"
        row_k: dict[str, float] = {}
        for nm, fn in (
            ("w12_9_sparse_fixed", lambda: sparse_signed_add_w12_metal(xk, a_b, b_b, transpose_64x12=False)),
            ("w12_9_sparse_transpose", lambda: sparse_signed_add_w12_metal(xk, a_b, b_b, transpose_64x12=True)),
            ("dense12_metal", lambda: dense_block_12_metal(xk, m_b, a_b, b_b, transpose_64x12=False)),
            ("paley_block_rot_metal", lambda: fused_block_rot_metal(xk, m_b, a_b, b_b)),
        ):
            y_k = fn()
            mx.eval(y_k)
            tk0 = time.perf_counter_ns()
            for _ in range(50):
                y_k = fn()
                mx.eval(y_k)
            row_k[nm] = round((time.perf_counter_ns() - tk0) / 50e3, 2)
        local_kernel_us[tag] = row_k
    kern_qual["local_dispatch_us"] = local_kernel_us
    print("[Y9] Metal kernels qualified & microbenchmarked OK", flush=True)

    # 2. Load v3_train & seal FRESH post-selection confirmation split
    corpus = build_or_load_v3_sealed_corpus(REPO_ROOT, CORPUS_DIR, vocab_size=2048, near_dup_jaccard_threshold=0.25)
    vocab = int(corpus["tokenizer"].get_vocab_size())
    train_stream = np.asarray(corpus["streams"]["v3_train"], dtype=np.int32)
    confirm = _build_y9_fresh_confirm_split(corpus)
    confirm_docs = confirm["docs"]
    confirm_json_path = EXPORT_DIR / "y9_confirm_docs.json"
    confirm_json_path.parent.mkdir(parents=True, exist_ok=True)
    confirm_json_path.write_text(json.dumps(confirm_docs))
    print(f"[Y9] Fresh confirm sealed: {confirm['manifest']['n_docs']} docs ({confirm['manifest']['n_code']}c/{confirm['manifest']['n_prose']}p)", flush=True)

    # 3. Stage 1: 60-step screen (3 seeds) & Stage 2: 160-step (5 seeds)
    stage_60: dict[str, Any] = {}
    for arm in FINALISTS:
        vals = []
        for sd in SEEDS_3:
            mod, meta = _train_one(arm, sd, 60, train_stream, vocab)
            loss_q = _eval_quick_docs(mod, confirm_docs)
            vals.append({"seed": sd, "confirm_nats": loss_q, **meta})
        stage_60[arm] = {"mean_nats": round(sum(v["confirm_nats"] for v in vals) / len(vals), 5), "seeds": vals}
        print(f"[Y9-60] {arm}: {stage_60[arm]['mean_nats']:.4f}", flush=True)

    stage_160: dict[str, Any] = {}
    for arm in FINALISTS:
        vals = []
        for sd in SEEDS_5:
            mod, meta = _train_one(arm, sd, 160, train_stream, vocab)
            loss_q = _eval_quick_docs(mod, confirm_docs)
            vals.append({"seed": sd, "confirm_nats": loss_q, **meta})
        stage_160[arm] = {"mean_nats": round(sum(v["confirm_nats"] for v in vals) / len(vals), 5), "seeds": vals}
        print(f"[Y9-160] {arm}: {stage_160[arm]['mean_nats']:.4f}", flush=True)

    # 4. Stage 3: 640-step DECISIVE confirmation across ALL 5 paired seeds + REAL BINARY EXPORT + 35 FRESH RELOADS!
    stage_640: dict[str, Any] = {}
    for arm in FINALISTS:
        seed_rows = []
        for sd in SEEDS_5:
            mod, meta = _train_one(arm, sd, 640, train_stream, vocab)
            # In-memory packed reference
            in_mem_loss, in_mem_lg = _eval_in_mem_packed(mod, confirm_docs)
            art_path = EXPORT_DIR / f"{arm}_s{sd}_640.safetensors"
            exp_info = _export_y9_artifact(mod, art_path)
            # Free model before fresh reload subprocess!
            del mod
            mx.clear_cache()

            # Fresh Python subprocess reload (run HW timing on seed 101 to keep exclusive timing clean & bounded!)
            bench_hw = 1 if sd == 101 else 0
            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "llmopt.weightspace.phase_y9_long_horizon_exported_metal_models",
                    "--reload-worker",
                    str(art_path),
                    arm,
                    str(sd),
                    str(confirm_json_path),
                    str(bench_hw),
                ],
                capture_output=True,
                text=True,
                timeout=180,
            )
            if proc.returncode != 0:
                raise RuntimeError(f"Reload failed for {arm} s{sd}: {proc.stderr[:600]}")
            rel = json.loads(proc.stdout.strip().splitlines()[-1])
            assert rel["sha256_loaded"] == exp_info["sha256"]
            drift = abs(rel["overall_nats"] - in_mem_loss)
            assert math.isfinite(rel["overall_nats"]) and drift <= 1e-3, f"Drift {drift} on {arm} s{sd}"
            lg_a = np.asarray(rel["first_logits_sample"], dtype=np.float32)
            lg_b = np.asarray(in_mem_lg, dtype=np.float32)
            max_lg_diff = float(np.max(np.abs(lg_a - lg_b))) if lg_a.size and lg_b.size else 0.0
            greedy_diff = int(np.sum(np.argmax(lg_a, axis=-1) != np.argmax(lg_b, axis=-1))) if lg_a.size and lg_b.size else 0
            seed_rows.append(
                {
                    "seed": sd,
                    **meta,
                    "export_bytes": exp_info["bytes"],
                    "export_sha256": exp_info["sha256"],
                    "reload_load_ms": rel["load_ms"],
                    "reload_peak_rss_bytes": rel["peak_rss_bytes"],
                    "reload_metal_peak_bytes": rel["metal_peak_bytes"],
                    "in_mem_packed_nats": round(in_mem_loss, 5),
                    "reloaded_overall_nats": rel["overall_nats"],
                    "reloaded_code_nats": rel["code_nats"],
                    "reloaded_prose_nats": rel["prose_nats"],
                    "reload_drift_nats": round(drift, 6),
                    "max_logit_diff": round(max_lg_diff, 6),
                    "greedy_token_diffs": greedy_diff,
                    "doc_losses": rel["doc_losses"],
                    "hw_bench": rel["hw_bench"],
                }
            )
        mean_all = sum(r["reloaded_overall_nats"] for r in seed_rows) / len(seed_rows)
        code_vals = [r["reloaded_code_nats"] for r in seed_rows if r["reloaded_code_nats"] is not None]
        prose_vals = [r["reloaded_prose_nats"] for r in seed_rows if r["reloaded_prose_nats"] is not None]
        mean_code = (sum(code_vals) / len(code_vals)) if code_vals else None
        mean_prose = (sum(prose_vals) / len(prose_vals)) if prose_vals else None
        # Doc-level bootstrap averaged per doc across 5 seeds
        avg_doc_losses = [
            sum(r["doc_losses"][di] for r in seed_rows) / len(seed_rows)
            for di in range(len(seed_rows[0]["doc_losses"]))
        ]
        stage_640[arm] = {
            "mean_reloaded_overall_nats": round(mean_all, 5),
            "mean_reloaded_code_nats": round(mean_code, 5) if mean_code is not None else None,
            "mean_reloaded_prose_nats": round(mean_prose, 5) if mean_prose is not None else None,
            "export_bytes_seed101": seed_rows[0]["export_bytes"],
            "max_reload_drift_nats": max(r["reload_drift_nats"] for r in seed_rows),
            "all_5_reloaded_fresh_subprocess": len(seed_rows) == 5,
            "doc_bootstrap_ci95": _doc_bootstrap_ci(avg_doc_losses),
            "hw_bench_seed101": seed_rows[0]["hw_bench"],
            "seeds": [{k: v for k, v in r.items() if k != "doc_losses"} for r in seed_rows],
        }
        code_s = f"{mean_code:.4f}" if mean_code is not None else "n/a"
        prose_s = f"{mean_prose:.4f}" if mean_prose is not None else "n/a"
        print(
            f"[Y9-640] {arm}: overall={mean_all:.4f} (code={code_s}, prose={prose_s}) "
            f"bytes={seed_rows[0]['export_bytes']:,} ctx64_b1={seed_rows[0]['hw_bench']['ctx64_b1']['decode_tok_s']} tok/s",
            flush=True,
        )

    # 5. Matched-wall comparison (10.0 s budget, seed 101)
    matched_wall = {}
    for arm in FINALISTS:
        mod, meta = _train_one(arm, 101, 10_000, train_stream, vocab, wall_cap_s=10.0)
        q_loss = _eval_quick_docs(mod, confirm_docs)
        matched_wall[arm] = {"confirm_nats": q_loss, **meta}
        del mod
        mx.clear_cache()

    # 6. Paired Student-t tests vs W12_k9_Metal_Fixed and W12_k9_Metal_Transpose with Holm-Bonferroni correction
    w9_vals = [r["reloaded_overall_nats"] for r in stage_640["W12_k9_Metal_Fixed"]["seeds"]]
    pairwise_raw = []
    for arm in FINALISTS:
        if arm == "W12_k9_Metal_Fixed":
            continue
        other_vals = [r["reloaded_overall_nats"] for r in stage_640[arm]["seeds"]]
        pairwise_raw.append({"comparison": f"W12_k9_Metal_Fixed - {arm}", **_paired_t_summary(w9_vals, other_vals)})
    pairwise_holm = _holm_bonferroni(pairwise_raw)

    w9t_vals = [r["reloaded_overall_nats"] for r in stage_640["W12_k9_Metal_Transpose"]["seeds"]]
    pairwise_t_raw = []
    for arm in FINALISTS:
        if arm == "W12_k9_Metal_Transpose":
            continue
        other_vals = [r["reloaded_overall_nats"] for r in stage_640[arm]["seeds"]]
        pairwise_t_raw.append({"comparison": f"W12_k9_Metal_Transpose - {arm}", **_paired_t_summary(w9t_vals, other_vals)})
    pairwise_t_holm = _holm_bonferroni(pairwise_t_raw)

    receipt = {
        "study": "PHASE_Y9_LONG_HORIZON_EXPORTED_METAL_MODELS",
        "scipy_imported": "scipy" in sys.modules,
        "metal_kernel_qualification": kern_qual,
        "confirm_split_manifest": confirm["manifest"],
        "stage_60_3seeds": stage_60,
        "stage_160_5seeds": stage_160,
        "stage_640_5seeds_reloaded": stage_640,
        "matched_wall_10s_seed101": matched_wall,
        "paired_t_tests_640_vs_W12_k9_holm": pairwise_holm,
        "paired_t_tests_640_vs_W12_k9_transpose_holm": pairwise_t_holm,
        "wall_seconds": round(time.perf_counter() - t0, 3),
        "peak_rss_bytes": _peak_rss_bytes(),
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "--reload-worker":
        res = _reload_worker_cli(sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5], int(sys.argv[6]))
        print(json.dumps(res))
    else:
        rec = run_phase_y9()
        print(
            json.dumps(
                {
                    "status": "OK",
                    "out": str(OUT_PATH),
                    "stage_640": {
                        k: (v["mean_reloaded_overall_nats"], v["export_bytes_seed101"], v["hw_bench_seed101"]["ctx64_b1"]["decode_tok_s"])
                        for k, v in rec["stage_640_5seeds_reloaded"].items()
                    },
                    "holm": [(r["comparison"], r["mean_diff_a_minus_b"], r["p_holm"]) for r in rec["paired_t_tests_640_vs_W12_k9_holm"]],
                    "wall_s": rec["wall_seconds"],
                },
                indent=2,
            )
        )
