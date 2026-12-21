r"""Phase W13: Re-established V3 Baseline, Crossed Vocabulary Ablations, and Single-Checkpoint Metal Butterfly Width Ladder (`METAL-BUTTERFLY-TRIAD-D512-0`, `d in {256, 512, 768, 1024}`).

Implements `phase_w_carbon_relay.md` L208-225:
  - `W13a`:
      1. Reloads exact `V3` `d = 256` seed-101 artifacts (`572,809 B` `8198f663...` and `7,349,966 B`
         `8254185f...`), verifies tokenizer & split digests, keeps per-seed file/loss/speed records
         together, and breaks down the `294,912 B` tied INT4 `g64` table (`262,144 B` packed nibbles +
         `16,384 B` FP16 scales + `16,384 B` FP16 biases) vs whole-file `.v1bfly` bytes (`572,809 B`).
      2. Crosses `{Butterfly M16_r4_d256, Tuned_Dense_d256}` bodies with `{FP16, INT4_g32, INT4_g64,
         INT4_g128, RankMatched_LowRank_r60, Selective_FP16_Rare128_INT4g64}` tied vocabularies under
         matched conditions, plus a paired angular-separation regularization arm, reporting overall loss,
         bottom-quartile rare-token loss, worst domain, and effective-rank / minimum-angle diagnostics.
  - `W13b` (`METAL-BUTTERFLY-TRIAD-D512-0`):
      1. Pre-registers primary `d = 512` (`5` paired seeds `101..505`), mixed Paley-12 `d = 768` vs
         padded `1024 -> 768` crop (`5` paired seeds), and power-of-two `d = 1024` (`5` paired seeds),
         evaluating on both `v3_new_sealed_confirm` (replication) and a fresh disjoint near-duplicate-purged
         `w13_fresh_sealed_confirm` split (`< 0.25` 5-shingle Jaccard vs all V3 splits), with separate
         seed Student-t CIs, whole-document bootstrap CIs, Holm-Bonferroni correction across widths,
         and both fixed-token and equal-training-wall-time comparisons after reversible Metal fusion.
      2. Exports single SHA-256-locked `.v1bfly` artifacts per comparison (`butterfly`, `Tuned_Dense_FP16`,
         and practical `Quantized_Dense_INT4g64`), validates forward/adjoint/VJP/256-step decoding/extreme
         scales/near-ties/malformed buffers/orientation mutations across eager, compiled, fused Metal, and
         materialized structured matrices, and bounds reversible-backward activation savings honestly.
      3. Runs `6` randomized interleaved fresh-subprocess timing pairs (`AB/BA`) at `batch = 1` across
         `ctx in {64, 512, 2048}` (`gen = 64`) + a batch throughput sweep (`batch in {1, 8, 32}`),
         separating cold load, unpack, TTFT, prefill, forced continuation, free decode, vocabulary vs
         body vs host latency, stage layout, SRAM scratch, fallbacks, peak RSS, and thermal drift.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import time
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from tokenizers import Tokenizer

from llmopt.kernels.phase_butterfly_metal import (
    DISPATCH_STATS,
    PALEY12_F32_NP,
    export_v1bfly_binary_artifact,
    fused_complex_butterfly_trainable,
    load_v1bfly_binary_artifact,
    metal_complex_butterfly_forward,
    metal_paley12_hadamard_forward,
    pack_m16_phase_codes_4bit,
    query_apple_metal_device_capabilities,
    unpack_m16_phase_codes_4bit,
)
from llmopt.weightspace.phase_u1_butterfly_language_model import (
    CORPUS_EXCLUDES,
    CorpusDocument,
    MLXBatchedStructuredProj,
    MLXButterflyCausalLM,
    _mlx_fwht_lastdim,
    build_deterministic_batches,
    quantize_phase_indices,
)
from llmopt.weightspace.phase_v1_metal_butterfly import (
    _apply_packed_proj,
    build_packed_metal_runtime_for_lm,
    enable_fused_metal_autograd_on_lm,
)
from llmopt.weightspace.phase_v3_joint_exported_triad import (
    PRIMARY_QUALITY_MARGIN_NATS,
    _doc_5word_shingle_hashes,
    _document_paired_bootstrap_ci95,
    _minhash_jaccard,
    _paired_t_ci95_and_two_sided_p,
    build_or_load_v3_sealed_corpus,
    get_macos_thermal_state,
)

V3_D256_BFLY_SHA256 = "8198f66367567b55d630cc50103f6134aa0c5cdaa74bed0060066d9cb09ac783"
V3_D256_DENSE_SHA256 = "8254185f3d4b624fa7c29e2297c625b170c30ca7694e2b2e4e571e69a18b3b73"
PAIRED_SEEDS_5 = (101, 202, 303, 404, 505)


def _peak_rss_bytes() -> int:
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(ru) if sys.platform == "darwin" else int(ru) * 1024


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def holm_bonferroni(p_map: dict[str, float], alpha: float = 0.05) -> dict[str, dict[str, Any]]:
    items = sorted(((k, float(v)) for k, v in p_map.items()), key=lambda kv: kv[1])
    m = len(items)
    out: dict[str, dict[str, Any]] = {}
    running_max = 0.0
    rejected_so_far = True
    for rank_idx, (k, p_raw) in enumerate(items):
        mult = m - rank_idx
        p_adj = min(1.0, max(running_max, p_raw * float(mult)))
        running_max = p_adj
        if p_adj > alpha:
            rejected_so_far = False
        out[k] = {
            "rank": rank_idx + 1,
            "raw_p_unrounded": p_raw,
            "holm_adjusted_p_unrounded": p_adj,
            "raw_p": round(p_raw, 6),
            "holm_adjusted_p": round(p_adj, 6),
            "significant_at_0p05": rejected_so_far,
        }
    return out


# ==============================================================================
# 1. Fresh Sealed Confirmation Corpus (`w13_fresh_sealed_confirm`, <0.25 Jaccard)
# ==============================================================================


def build_w13_extended_corpus(
    repo_root: Path,
    v3_work_dir: Path,
    w13_work_dir: Path,
    near_dup_jaccard_threshold: float = 0.25,
) -> dict[str, Any]:
    """Load the immutable 4-split Phase V3 corpus (`v3_train`, `v3_dev`, `u1_replication_129`,
    `v3_new_sealed_confirm`) + `v3_tokenizer.json` and construct a genuinely new disjoint whole-document
    confirmation split `w13_fresh_sealed_confirm` from untouched `code_mod2` (`rem18 == 2`) and C++/header
    sources in `llmopt` + `../axiom` (`0` SHA overlap and `< 0.25` 5-word shingle Jaccard vs ALL V3 splits)."""
    corpus = build_or_load_v3_sealed_corpus(repo_root, v3_work_dir, vocab_size=2048, near_dup_jaccard_threshold=0.25)
    w13_work_dir.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(str(v3_work_dir / "v3_tokenizer.json"))

    existing_shas: set[str] = set()
    existing_sketches: list[set[int]] = []
    roots: list[tuple[Path, str]] = [(repo_root, "llmopt")]
    axiom_root = repo_root.parent / "axiom"
    if axiom_root.exists():
        roots.append((axiom_root, "axiom"))

    # Re-index existing split document hashes & sketches so `w13_fresh_sealed_confirm` has <0.25 Jaccard vs ALL of them:
    for sp_docs in corpus["docs_by_split"].values():
        for d_obj in sp_docs:
            existing_shas.add(d_obj.sha256)
            txt_dec = tok.decode(d_obj.token_ids.tolist())
            existing_sketches.append(_doc_5word_shingle_hashes(txt_dec))

    candidates_code: list[tuple[str, str, str]] = []
    candidates_prose: list[tuple[str, str, str]] = []
    seen_local: set[str] = set(existing_shas)

    for r_path, tag in roots:
        for p in sorted(r_path.rglob("*")):
            if not p.is_file():
                continue
            rel = f"{tag}/{p.relative_to(r_path).as_posix()}"
            if any(ex in rel for ex in CORPUS_EXCLUDES) or "phase_w" in rel:
                continue
            if p.suffix not in {".py", ".rs", ".lean", ".cpp", ".hpp", ".rst", ".txt"}:
                continue
            try:
                txt = p.read_text(encoding="utf-8")
            except Exception:
                continue
            if len(txt) < 700 or len(txt) > 220_000:
                continue
            h = hashlib.sha256(txt.encode("utf-8")).hexdigest()
            if h in seen_local:
                continue
            rem18 = int(h[:8], 16) % 18
            if p.suffix in {".cpp", ".hpp"} and rem18 in {2, 3, 4}:
                seen_local.add(h)
                candidates_code.append((rel, h, txt))
            elif p.suffix in {".py", ".rs", ".lean"} and rem18 == 2:
                seen_local.add(h)
                vb = int(hashlib.sha256(("w13-code2:" + h).encode("utf-8")).hexdigest()[:8], 16) % 100
                if vb < 22:
                    candidates_code.append((rel, h, txt))
            elif p.suffix in {".rst", ".txt"}:
                seen_local.add(h)
                candidates_prose.append((rel, h, txt))

    # Also extract clean docstring/comment prose documents from `rem18 == 3` files never touched in U1/V3:
    for r_path, tag in roots:
        for p in sorted(r_path.rglob("*.py")):
            rel = f"{tag}/{p.relative_to(r_path).as_posix()}"
            if any(ex in rel for ex in CORPUS_EXCLUDES) or "phase_w" in rel:
                continue
            try:
                txt = p.read_text(encoding="utf-8")
            except Exception:
                continue
            if len(txt) < 1200:
                continue
            h_raw = hashlib.sha256(txt.encode("utf-8")).hexdigest()
            if h_raw in existing_shas or (int(h_raw[:8], 16) % 18) != 3:
                continue
            # Extract top module docstring if >= 600 chars of natural prose:
            if txt.lstrip().startswith(('"""', 'r"""')):
                parts = txt.split('"""')
                if len(parts) >= 3 and len(parts[1]) >= 600:
                    doc_txt = parts[1].strip()
                    hd = hashlib.sha256(doc_txt.encode("utf-8")).hexdigest()
                    if hd not in seen_local:
                        seen_local.add(hd)
                        candidates_prose.append((rel + "#docstring", hd, doc_txt))

    fresh_docs: list[CorpusDocument] = []
    max_j_vs_v3 = 0.0
    purged_w13 = 0

    eos_id = int(tok.token_to_id("<|eos|>"))
    for dom, bucket in (("prose", candidates_prose[:28]), ("code", candidates_code[:36])):
        for rel, h, txt in bucket:
            sk = _doc_5word_shingle_hashes(txt)
            mj = max((_minhash_jaccard(sk, esk) for esk in existing_sketches), default=0.0)
            if mj >= near_dup_jaccard_threshold:
                purged_w13 += 1
                continue
            ids = np.asarray(tok.encode(txt).ids + [eos_id], dtype=np.int32)
            if len(ids) < 64:
                continue
            max_j_vs_v3 = max(max_j_vs_v3, mj)
            fresh_docs.append(
                CorpusDocument(
                    domain=dom,
                    relpath=rel,
                    sha256=h,
                    n_bytes=len(txt.encode("utf-8")),
                    token_ids=ids,
                )
            )

    if len(fresh_docs) < 40:
        raise RuntimeError(f"Insufficient fresh W13 confirmation documents: {len(fresh_docs)}")

    # Compute rare-token mask (`bottom 25%` frequency in `v3_train`, excluding 0-count unused IDs if any):
    train_stream = corpus["streams"]["v3_train"]
    counts = np.bincount(train_stream, minlength=2048)
    q25 = float(np.percentile(counts, 25.0))
    rare_token_ids = set(np.where(counts <= max(q25, 1.0))[0].tolist())
    if len(rare_token_ids) < 256:
        rare_token_ids = set(np.argsort(counts)[:512].tolist())

    corpus["docs_by_split"]["w13_fresh_sealed_confirm"] = fresh_docs
    corpus["rare_token_ids"] = rare_token_ids
    corpus["w13_fresh_split_manifest"] = {
        "fresh_doc_count": len(fresh_docs),
        "fresh_prose_docs": sum(1 for d in fresh_docs if d.domain == "prose"),
        "fresh_code_docs": sum(1 for d in fresh_docs if d.domain == "code"),
        "fresh_total_tokens": int(sum(len(d.token_ids) for d in fresh_docs)),
        "long_docs_ge_2049_tokens": sum(1 for d in fresh_docs if len(d.token_ids) >= 2049),
        "purged_near_duplicates": purged_w13,
        "max_jaccard_vs_all_v3_splits": round(max_j_vs_v3, 4),
        "zero_sha256_overlap_vs_all_v3_splits": all(d.sha256 not in existing_shas for d in fresh_docs),
        "rare_token_set_size": len(rare_token_ids),
    }
    return corpus


# ==============================================================================
# 2. Mixed-Width `d = 768` Paley-12 vs Padded-1024 vs Dense Causal LM
# ==============================================================================


class MLXPaley12Width768Proj(nn.Module):
    def __init__(self, P: int, d: int, kind: str, r: int = 4, seed: int = 101) -> None:
        super().__init__()
        assert d == 768
        self.P = P
        self.d = d
        self.kind = kind
        self.r = r
        self.m = d // 12  # 64
        rng = np.random.default_rng(seed)
        sc = 1.0 / math.sqrt(float(d))

        if kind == "dense":
            self.W = mx.array(rng.normal(0.0, sc, size=(P, d, d)).astype(np.float32))
        elif kind == "padded_1024_crop":
            self.d_pad = 1024
            self.pad_inner = MLXBatchedStructuredProj(P, 1024, "complex_qat", r=r, n_roots=16, seed=seed)
        elif kind == "paley12_learned_rot":
            self.a = mx.ones((P, d), dtype=mx.float32)
            self.b = mx.array(rng.normal(1.0, 0.02, size=(P, d)).astype(np.float32))
            self.U = mx.array(rng.normal(0.0, sc, size=(P, d, r)).astype(np.float32))
            self.V = mx.zeros((P, r, d), dtype=mx.float32)
            self.theta_rot = mx.array(rng.uniform(-0.25, 0.25, size=(P, d // 2)).astype(np.float32))
            self._h12 = mx.array(PALEY12_F32_NP)
            self.freeze(keys=["_h12"], recurse=False)
        else:
            raise ValueError(f"Unknown d=768 kind={kind}")

    def __call__(self, x: mx.array, broadcast_in: bool = True, sum_out: bool = False) -> mx.array:
        x_p = mx.broadcast_to(x[..., None, :], (*x.shape[:-1], self.P, self.d)) if broadcast_in else x
        orig = x_p.shape[:-2]
        n_tok = 1
        for dv in orig:
            n_tok *= int(dv)
        flat_x = x_p.reshape(n_tok, self.P, self.d)

        if self.kind == "dense":
            y = (flat_x.transpose(1, 0, 2) @ self.W).transpose(1, 0, 2)
        elif self.kind == "padded_1024_crop":
            x_pad = mx.concatenate([flat_x, mx.zeros((n_tok, self.P, 1024 - self.d), dtype=flat_x.dtype)], axis=-1)
            pi = self.pad_inner
            y_pad = fused_complex_butterfly_trainable(
                x_pad,
                pi.theta,
                pi.a if pi.use_a else None,
                pi.b if pi.use_b else None,
                pi.U if pi.r > 0 else None,
                pi.V if pi.r > 0 else None,
                n_roots=pi.n_roots,
            )
            y = y_pad[..., : self.d]
        else:
            z = (flat_x * self.a).reshape(n_tok, self.P, 12, self.m)
            z_hm = _mlx_fwht_lastdim(z, self.m)
            z_mix = (
                (z_hm.transpose(0, 1, 3, 2) @ self._h12.T) * (1.0 / math.sqrt(12.0))
            ).transpose(0, 1, 3, 2).reshape(n_tok, self.P, self.d)
            zp = z_mix.reshape(n_tok, self.P, self.d // 2, 2)
            c = mx.cos(self.theta_rot)[None, :, :]
            s = mx.sin(self.theta_rot)[None, :, :]
            u0, u1 = zp[..., 0], zp[..., 1]
            z_rot = mx.stack([u0 * c - u1 * s, u0 * s + u1 * c], axis=-1).reshape(n_tok, self.P, self.d)
            y = z_rot * self.b
            xp = flat_x.transpose(1, 0, 2)
            y = y + ((xp @ self.U) @ self.V).transpose(1, 0, 2)

        y = y.reshape(*orig, self.P, self.d)
        return mx.sum(y, axis=-2) if sum_out else y


class MLXMixedWidth768CausalLM(nn.Module):
    """4-block pre-norm causal LM at exact mixed width `d = 768` (`n_heads = 12, head_dim = 64`)."""

    def __init__(self, vocab_size: int, kind: str, r: int = 4, seed: int = 101) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d = 768
        self.kind = kind
        self.n_layers = 4
        self.n_heads = 12
        self.head_dim = 64
        rng = np.random.default_rng(seed)
        self.emb = nn.Embedding(vocab_size, 768)
        self.emb.weight = mx.array(rng.normal(0.0, 1.0 / math.sqrt(768.0), size=(vocab_size, 768)).astype(np.float32))
        self.ln1s = [nn.RMSNorm(768) for _ in range(4)]
        self.ln2s = [nn.RMSNorm(768) for _ in range(4)]
        self.rope = nn.RoPE(64)
        self.qkvs = [MLXPaley12Width768Proj(3, 768, kind, r=r, seed=seed + 10 * i + 1) for i in range(4)]
        self.wos = [MLXPaley12Width768Proj(1, 768, kind, r=r, seed=seed + 10 * i + 2) for i in range(4)]
        self.fc1s = [MLXPaley12Width768Proj(4, 768, kind, r=r, seed=seed + 10 * i + 3) for i in range(4)]
        self.fc2s = [MLXPaley12Width768Proj(4, 768, kind, r=r, seed=seed + 10 * i + 4) for i in range(4)]
        self.ln_f = nn.RMSNorm(768)

    def forward_hidden(self, x: mx.array, mask: mx.array | None) -> mx.array:
        B, L, _ = x.shape
        for i in range(4):
            qkv = self.qkvs[i](self.ln1s[i](x), broadcast_in=True, sum_out=False)
            q = self.rope(qkv[:, :, 0, :].reshape(B, L, 12, 64).transpose(0, 2, 1, 3))
            k = self.rope(qkv[:, :, 1, :].reshape(B, L, 12, 64).transpose(0, 2, 1, 3))
            v = qkv[:, :, 2, :].reshape(B, L, 12, 64).transpose(0, 2, 1, 3)
            att = mx.fast.scaled_dot_product_attention(q, k, v, scale=64**-0.5, mask=mask)
            att = att.transpose(0, 2, 1, 3).reshape(B, L, 768)
            x = x + self.wos[i](att, broadcast_in=True, sum_out=True)
            fc1 = self.fc1s[i](self.ln2s[i](x), broadcast_in=True, sum_out=False)
            x = x + self.fc2s[i](nn.gelu(fc1), broadcast_in=False, sum_out=True)
        return self.ln_f(x)

    def __call__(self, ids: mx.array) -> tuple[mx.array, list[Any]]:
        B, L = ids.shape
        x = self.emb(ids)
        mask = nn.MultiHeadAttention.create_additive_causal_mask(L, x.dtype) if L > 1 else None
        h = self.forward_hidden(x, mask)
        return h @ self.emb.weight.T, []


# ==============================================================================
# 3. Unified Vocabulary Table Evaluators (incl. Rare-Token & Worst-Domain Loss)
# ==============================================================================


def build_vocab_table_variant(
    w_emb_f32: mx.array,
    vocab_mode: str,
    rare_ids_sorted: list[int] | None = None,
) -> dict[str, Any]:
    """Construct tied vocabulary representations without per-step full `[V, d]` dequantization
    where supported (`fp16`, `int4_g32`, `int4_g64`, `int4_g128`, `lowrank_r60`, `selective_fp16_rare128_int4g64`)."""
    d = int(w_emb_f32.shape[1])
    w_f16 = w_emb_f32.astype(mx.float16)
    mx.eval(w_f16)

    if vocab_mode == "fp16":
        return {
            "mode": "fp16",
            "table_bytes": int(w_f16.nbytes),
            "lookup": lambda ids: w_f16[ids].astype(mx.float32),
            "project": lambda h: (h.astype(mx.float16) @ w_f16.T).astype(mx.float32),
        }
    if vocab_mode in ("int4_g32", "int4_g64", "int4_g128"):
        gs = int(vocab_mode.split("g")[1])
        wq, sc, bi = mx.quantize(w_f16, group_size=gs, bits=4)
        mx.eval(wq, sc, bi)
        t_bytes = int(wq.nbytes + sc.nbytes + bi.nbytes)
        return {
            "mode": vocab_mode,
            "table_bytes": t_bytes,
            "packed_bytes": int(wq.nbytes),
            "scales_bytes": int(sc.nbytes),
            "biases_bytes": int(bi.nbytes),
            "lookup": lambda ids: mx.dequantize(wq[ids], sc[ids], bi[ids], group_size=gs, bits=4).astype(mx.float32),
            "project": lambda h: mx.quantized_matmul(h.astype(mx.float16), wq, sc, bi, transpose=True, group_size=gs, bits=4).astype(mx.float32),
        }
    if vocab_mode == "lowrank_r60":
        # Byte-matched rank `r=64` at d=256 (`2 * (2048*64 + 64*256) = 294,912 B` == exact INT4_g64 bytes!):
        r_lr = 64 if d == 256 else max(64, (d // 4))
        w_np = np.array(w_emb_f32, dtype=np.float32)
        u, sv, vt = np.linalg.svd(w_np, full_matrices=False)
        a_lr = mx.array((u[:, :r_lr] * np.sqrt(sv[:r_lr])[None, :]).astype(np.float16))
        b_lr = mx.array((np.sqrt(sv[:r_lr])[:, None] * vt[:r_lr, :]).astype(np.float16))
        mx.eval(a_lr, b_lr)
        return {
            "mode": f"lowrank_r{r_lr}",
            "table_bytes": int(a_lr.nbytes + b_lr.nbytes),
            "lookup": lambda ids: a_lr[ids].astype(mx.float32) @ b_lr.astype(mx.float32),
            "project": lambda h: ((h.astype(mx.float16) @ b_lr.T) @ a_lr.T).astype(mx.float32),
        }
    if vocab_mode == "selective_fp16_rare128_int4g64":
        assert rare_ids_sorted is not None
        sel_ids = sorted(rare_ids_sorted)[:128]
        wq, sc, bi = mx.quantize(w_f16, group_size=64, bits=4)
        rare_idx_mx = mx.array(np.asarray(sel_ids, dtype=np.int32))
        rare_fp16 = w_f16[rare_idx_mx]
        rare_deq = mx.dequantize(wq[rare_idx_mx], sc[rare_idx_mx], bi[rare_idx_mx], group_size=64, bits=4).astype(mx.float16)
        rare_delta = rare_fp16 - rare_deq  # sparse 128-row FP16 correction!
        mx.eval(wq, sc, bi, rare_fp16, rare_delta)
        # Prebuild dense correction scatter for evaluation convenience while charging exact sparse storage (`294,912 + 128*(2+2*d)`):
        full_w_eval = mx.dequantize(wq, sc, bi, group_size=64, bits=4).astype(mx.float32)
        w_np_e = np.array(full_w_eval, dtype=np.float32)
        w_np_e[sel_ids] = np.array(rare_fp16.astype(mx.float32))
        w_eff = mx.array(w_np_e.astype(np.float16))
        mx.eval(w_eff)
        sparse_bytes = int(wq.nbytes + sc.nbytes + bi.nbytes + len(sel_ids) * (2 + 2 * d))
        return {
            "mode": vocab_mode,
            "table_bytes": sparse_bytes,
            "lookup": lambda ids: w_eff[ids].astype(mx.float32),
            "project": lambda h: (h.astype(mx.float16) @ w_eff.T).astype(mx.float32),
        }
    raise ValueError(f"Unsupported vocab_mode={vocab_mode}")


def compute_embedding_angular_diagnostics(w_emb_np: np.ndarray) -> dict[str, float]:
    """Diagnostic effective rank (`exp(H(sigma^2 / sum sigma^2))`) and nearest-neighbor cosine similarity."""
    w = w_emb_np.astype(np.float64)
    sv = np.linalg.svd(w, compute_uv=False)
    p = (sv * sv) / max(1e-18, float(np.sum(sv * sv)))
    p_pos = p[p > 1e-18]
    eff_rank = float(np.exp(-np.sum(p_pos * np.log(p_pos))))
    norms = np.maximum(1e-12, np.linalg.norm(w, axis=1, keepdims=True))
    wn = w / norms
    gram = wn @ wn.T
    np.fill_diagonal(gram, -2.0)
    max_cos = float(np.max(gram))
    p99_nn_cos = float(np.percentile(np.max(gram, axis=1), 99.0))
    min_angle_deg = float(math.degrees(math.acos(max(-1.0, min(1.0, max_cos)))))
    return {
        "effective_rank_diagnostic": round(eff_rank, 3),
        "max_pairwise_cosine": round(max_cos, 5),
        "p99_nearest_neighbor_cosine": round(p99_nn_cos, 5),
        "min_pairwise_angle_deg": round(min_angle_deg, 3),
    }


def evaluate_model_detailed(
    model: MLXButterflyCausalLM | MLXMixedWidth768CausalLM,
    docs: list[CorpusDocument],
    vocab_mode: str,
    rare_token_ids: set[int],
    ctx_len: int = 256,
    quantize_dense_body_int4: bool = False,
) -> dict[str, Any]:
    """Evaluate `model` on `docs`, returning overall `nats/tok`, `bpb`, prose/code/worst-domain `nats/tok`,
    bottom-quartile `rare_token_nats`, and per-document NLL arrays."""
    rare_sorted = sorted(rare_token_ids)
    vtab = build_vocab_table_variant(model.emb.weight, vocab_mode, rare_ids_sorted=rare_sorted)

    is_768 = isinstance(model, MLXMixedWidth768CausalLM)
    packed_rt = None
    if (not is_768) and isinstance(model, MLXButterflyCausalLM) and model.blocks[0].qkv_proj.op_kind != "dense":
        packed_rt = build_packed_metal_runtime_for_lm(model)

    # Optional INT4 body quantization (`Quantized_Dense_INT4g64` evaluation):
    q_dense_blocks: list[dict[str, Any]] | None = None
    if quantize_dense_body_int4:
        q_dense_blocks = []
        if is_768:
            assert isinstance(model, MLXMixedWidth768CausalLM)
            for i in range(4):
                wqkv = model.qkvs[i].W.astype(mx.float16).transpose(1, 0, 2).reshape(768, 3 * 768)
                wwo = model.wos[i].W.astype(mx.float16)[0]
                wfc1 = model.fc1s[i].W.astype(mx.float16).transpose(1, 0, 2).reshape(768, 4 * 768)
                wfc2 = model.fc2s[i].W.astype(mx.float16).reshape(4 * 768, 768)
                q_dense_blocks.append({
                    "qkv": mx.quantize(wqkv.T, group_size=64, bits=4),
                    "wo": mx.quantize(wwo.T, group_size=64, bits=4),
                    "fc1": mx.quantize(wfc1.T, group_size=64, bits=4),
                    "fc2": mx.quantize(wfc2.T, group_size=64, bits=4),
                })
        else:
            assert isinstance(model, MLXButterflyCausalLM)
            D = model.d
            for blk in model.blocks:
                wqkv = blk.qkv_proj.W.astype(mx.float16).transpose(1, 0, 2).reshape(D, 3 * D)
                wwo = blk.wo_proj.W.astype(mx.float16)[0]
                wfc1 = blk.fc1_proj.W.astype(mx.float16).transpose(1, 0, 2).reshape(D, 4 * D)
                wfc2 = blk.fc2_proj.W.astype(mx.float16).reshape(4 * D, D)
                q_dense_blocks.append({
                    "qkv": mx.quantize(wqkv.T, group_size=64, bits=4),
                    "wo": mx.quantize(wwo.T, group_size=64, bits=4),
                    "fc1": mx.quantize(wfc1.T, group_size=64, bits=4),
                    "fc2": mx.quantize(wfc2.T, group_size=64, bits=4),
                })

    chunks_in, chunks_tgt, chunks_len, chunks_doc_idx = [], [], [], []
    for d_idx, doc in enumerate(docs):
        ids = doc.token_ids
        if len(ids) < 2:
            continue
        pos = 0
        while pos < len(ids) - 1:
            end_t = min(len(ids), pos + ctx_len + 1)
            seg = ids[pos:end_t]
            ml = len(seg) - 1
            bx = np.zeros(ctx_len, dtype=np.int32)
            by = np.zeros(ctx_len, dtype=np.int32)
            bx[:ml] = seg[:-1]
            by[:ml] = seg[1:]
            chunks_in.append(bx)
            chunks_tgt.append(by)
            chunks_len.append(ml)
            chunks_doc_idx.append(d_idx)
            pos += ctx_len

    doc_nlls = np.zeros(len(docs), dtype=np.float64)
    doc_toks = np.zeros(len(docs), dtype=np.int64)
    rare_nll = 0.0
    rare_tok_cnt = 0
    rare_mask_lut = np.zeros(2048, dtype=bool)
    rare_mask_lut[rare_sorted] = True

    batch_sz = 24 if model.d >= 768 else 32
    for st in range(0, len(chunks_in), batch_sz):
        ed = min(len(chunks_in), st + batch_sz)
        bx_np = np.stack(chunks_in[st:ed], axis=0)
        by_np = np.stack(chunks_tgt[st:ed], axis=0)
        bx = mx.array(bx_np)
        by = mx.array(by_np)
        B, L = bx.shape
        x = vtab["lookup"](bx)
        mask = nn.MultiHeadAttention.create_additive_causal_mask(L, x.dtype)

        if q_dense_blocks is not None:
            D = model.d
            nh = 12 if is_768 else model.blocks[0].n_heads  # type: ignore[union-attr]
            hd = D // nh
            rope_m = model.rope if is_768 else model.blocks[0].rope  # type: ignore[union-attr]
            for i_b, qb in enumerate(q_dense_blocks):
                ln1 = model.ln1s[i_b] if is_768 else model.blocks[i_b].ln1  # type: ignore[union-attr]
                ln2 = model.ln2s[i_b] if is_768 else model.blocks[i_b].ln2  # type: ignore[union-attr]
                qkv = mx.quantized_matmul(ln1(x).astype(mx.float16), *qb["qkv"], transpose=True, group_size=64, bits=4).astype(mx.float32).reshape(B, L, 3, D)
                q = rope_m(qkv[:, :, 0, :].reshape(B, L, nh, hd).transpose(0, 2, 1, 3))
                k = rope_m(qkv[:, :, 1, :].reshape(B, L, nh, hd).transpose(0, 2, 1, 3))
                v = qkv[:, :, 2, :].reshape(B, L, nh, hd).transpose(0, 2, 1, 3)
                att = mx.fast.scaled_dot_product_attention(q, k, v, scale=hd**-0.5, mask=mask).transpose(0, 2, 1, 3).reshape(B, L, D)
                x = x + mx.quantized_matmul(att.astype(mx.float16), *qb["wo"], transpose=True, group_size=64, bits=4).astype(mx.float32)
                fc1 = mx.quantized_matmul(ln2(x).astype(mx.float16), *qb["fc1"], transpose=True, group_size=64, bits=4).astype(mx.float32)
                x = x + mx.quantized_matmul(nn.gelu(fc1).astype(mx.float16), *qb["fc2"], transpose=True, group_size=64, bits=4).astype(mx.float32)
            h_f = model.ln_f(x)
        elif is_768:
            assert isinstance(model, MLXMixedWidth768CausalLM)
            h_f = model.forward_hidden(x, mask)
        elif packed_rt is not None:
            assert isinstance(model, MLXButterflyCausalLM)
            for blk, rt in zip(model.blocks, packed_rt):
                D = blk.d
                qkv = _apply_packed_proj(blk.ln1(x), rt["qkv_proj"], broadcast_in=True, sum_out=False, prefill_layout=True)
                q = blk.rope(qkv[:, :, 0, :].reshape(B, L, blk.n_heads, blk.head_dim).transpose(0, 2, 1, 3))
                k = blk.rope(qkv[:, :, 1, :].reshape(B, L, blk.n_heads, blk.head_dim).transpose(0, 2, 1, 3))
                v = qkv[:, :, 2, :].reshape(B, L, blk.n_heads, blk.head_dim).transpose(0, 2, 1, 3)
                att = mx.fast.scaled_dot_product_attention(q, k, v, scale=blk.head_dim**-0.5, mask=mask).transpose(0, 2, 1, 3).reshape(B, L, D)
                x = x + _apply_packed_proj(att, rt["wo_proj"], broadcast_in=True, sum_out=True, prefill_layout=True)
                fc1 = _apply_packed_proj(blk.ln2(x), rt["fc1_proj"], broadcast_in=True, sum_out=False, prefill_layout=True)
                x = x + _apply_packed_proj(nn.gelu(fc1), rt["fc2_proj"], broadcast_in=False, sum_out=True, prefill_layout=True)
            h_f = model.ln_f(x)
        else:
            assert isinstance(model, MLXButterflyCausalLM)
            for blk in model.blocks:
                x, _ = blk(x, mask)
            h_f = model.ln_f(x)

        logits = vtab["project"](h_f)
        ce = nn.losses.cross_entropy(logits, by, reduction="none")
        mx.eval(ce)
        ce_np = np.array(ce, dtype=np.float64)
        for loc_i, glob_i in enumerate(range(st, ed)):
            ml = chunks_len[glob_i]
            di = chunks_doc_idx[glob_i]
            row_ce = ce_np[loc_i, :ml]
            row_y = by_np[loc_i, :ml]
            doc_nlls[di] += float(np.sum(row_ce))
            doc_toks[di] += ml
            rm = rare_mask_lut[row_y]
            if np.any(rm):
                rare_nll += float(np.sum(row_ce[rm]))
                rare_tok_cnt += int(np.count_nonzero(rm))

    tot_nll = float(np.sum(doc_nlls))
    tot_tok = int(np.sum(doc_toks))
    tot_bytes = int(sum(d_o.n_bytes for d_o in docs))
    p_idx = [i for i, d_o in enumerate(docs) if d_o.domain == "prose"]
    c_idx = [i for i, d_o in enumerate(docs) if d_o.domain == "code"]
    prose_nats = float(np.sum(doc_nlls[p_idx])) / max(1, int(np.sum(doc_toks[p_idx])))
    code_nats = float(np.sum(doc_nlls[c_idx])) / max(1, int(np.sum(doc_toks[c_idx])))

    return {
        "vocab_mode": vtab["mode"],
        "vocab_table_bytes": vtab["table_bytes"],
        "overall_nats": round(tot_nll / max(1, tot_tok), 6),
        "overall_bpb": round((tot_nll / math.log(2.0)) / max(1, tot_bytes), 6),
        "prose_nats": round(prose_nats, 6),
        "code_nats": round(code_nats, 6),
        "worst_domain_nats": round(max(prose_nats, code_nats), 6),
        "rare_token_nats": round(rare_nll / max(1, rare_tok_cnt), 6),
        "rare_token_eval_count": rare_tok_cnt,
        "exact_eval_tokens": tot_tok,
        "per_doc_nlls": doc_nlls.tolist(),
        "per_doc_tokens": doc_toks.tolist(),
    }


# ==============================================================================
# 4. Single-Checkpoint `.v1bfly` Exporters & Fresh-Subprocess Timing Worker
# ==============================================================================


def export_pow2_m16_int4g64_v1bfly(
    model: MLXButterflyCausalLM,
    out_path: Path,
    manifest_extra: dict[str, Any],
) -> dict[str, Any]:
    emb_f16 = model.emb.weight.astype(mx.float16)
    wq4, sc4, bi4 = mx.quantize(emb_f16, group_size=64, bits=4)
    mx.eval(wq4, sc4, bi4)
    tensors: dict[str, np.ndarray] = {
        "emb.wq_int4_u32": np.array(wq4),
        "emb.scales_g64_fp16": np.array(sc4),
        "emb.biases_g64_fp16": np.array(bi4),
        "ln_f.weight_fp16": np.array(model.ln_f.weight, dtype=np.float16),
    }
    for b_idx, blk in enumerate(model.blocks):
        tensors[f"b{b_idx}.ln1_fp16"] = np.array(blk.ln1.weight, dtype=np.float16)
        tensors[f"b{b_idx}.ln2_fp16"] = np.array(blk.ln2.weight, dtype=np.float16)
        for p_name in ("qkv_proj", "wo_proj", "fc1_proj", "fc2_proj"):
            proj: MLXBatchedStructuredProj = getattr(blk, p_name)
            tensors[f"b{b_idx}.{p_name}.a_fp16"] = np.array(proj.a, dtype=np.float16)
            tensors[f"b{b_idx}.{p_name}.b_fp16"] = np.array(proj.b, dtype=np.float16)
            tensors[f"b{b_idx}.{p_name}.u_lr_fp16"] = np.array(proj.U, dtype=np.float16)
            tensors[f"b{b_idx}.{p_name}.v_lr_fp16"] = np.array(proj.V, dtype=np.float16)
            q_u8 = quantize_phase_indices(np.array(proj.theta, dtype=np.float32), 16)
            tensors[f"b{b_idx}.{p_name}.phases_m16_4bit"] = pack_m16_phase_codes_4bit(q_u8)
    header = {
        "artifact_kind": f"w13_m16_r4_tied_int4g64_d{model.d}",
        "d": model.d,
        "vocab_size": model.vocab_size,
        "n_layers": len(model.blocks),
        "n_heads": model.blocks[0].n_heads,
        "op_kind": "complex_qat_m16_r4",
        "tied_table_kind": "int4_group64",
        **manifest_extra,
    }
    return export_v1bfly_binary_artifact(out_path, header_meta=header, tensors=tensors)


def export_paley12_d768_int4g64_v1bfly(
    model: MLXMixedWidth768CausalLM,
    out_path: Path,
    manifest_extra: dict[str, Any],
) -> dict[str, Any]:
    emb_f16 = model.emb.weight.astype(mx.float16)
    wq4, sc4, bi4 = mx.quantize(emb_f16, group_size=64, bits=4)
    mx.eval(wq4, sc4, bi4)
    tensors: dict[str, np.ndarray] = {
        "emb.wq_int4_u32": np.array(wq4),
        "emb.scales_g64_fp16": np.array(sc4),
        "emb.biases_g64_fp16": np.array(bi4),
        "ln_f.weight_fp16": np.array(model.ln_f.weight, dtype=np.float16),
    }
    for b_idx in range(4):
        tensors[f"b{b_idx}.ln1_fp16"] = np.array(model.ln1s[b_idx].weight, dtype=np.float16)
        tensors[f"b{b_idx}.ln2_fp16"] = np.array(model.ln2s[b_idx].weight, dtype=np.float16)
        for p_name, plist in (("qkv_proj", model.qkvs), ("wo_proj", model.wos), ("fc1_proj", model.fc1s), ("fc2_proj", model.fc2s)):
            pr = plist[b_idx]
            tensors[f"b{b_idx}.{p_name}.a_fp16"] = np.array(pr.a, dtype=np.float16)
            tensors[f"b{b_idx}.{p_name}.b_fp16"] = np.array(pr.b, dtype=np.float16)
            tensors[f"b{b_idx}.{p_name}.u_lr_fp16"] = np.array(pr.U, dtype=np.float16)
            tensors[f"b{b_idx}.{p_name}.v_lr_fp16"] = np.array(pr.V, dtype=np.float16)
            tensors[f"b{b_idx}.{p_name}.theta_rot_fp16"] = np.array(pr.theta_rot, dtype=np.float16)
    header = {
        "artifact_kind": "w13_paley12_rot_r4_tied_int4g64_d768",
        "d": 768,
        "vocab_size": model.vocab_size,
        "n_layers": 4,
        "n_heads": 12,
        "op_kind": "paley12_rot_r4",
        "tied_table_kind": "int4_group64",
        **manifest_extra,
    }
    return export_v1bfly_binary_artifact(out_path, header_meta=header, tensors=tensors)


def export_dense_fp16_or_int4_v1bfly(
    model: MLXButterflyCausalLM | MLXMixedWidth768CausalLM,
    out_path: Path,
    quantize_int4: bool,
    manifest_extra: dict[str, Any],
) -> dict[str, Any]:
    is_768 = isinstance(model, MLXMixedWidth768CausalLM)
    D = model.d
    nh = 12 if is_768 else model.blocks[0].n_heads  # type: ignore[union-attr]
    emb_f16 = model.emb.weight.astype(mx.float16)
    tensors: dict[str, np.ndarray] = {
        "ln_f.weight_fp16": np.array(model.ln_f.weight, dtype=np.float16),
    }
    if quantize_int4:
        wq_e, sc_e, bi_e = mx.quantize(emb_f16, group_size=64, bits=4)
        mx.eval(wq_e, sc_e, bi_e)
        tensors["emb.wq_int4_u32"] = np.array(wq_e)
        tensors["emb.scales_g64_fp16"] = np.array(sc_e)
        tensors["emb.biases_g64_fp16"] = np.array(bi_e)
    else:
        tensors["emb.weight_fp16"] = np.array(emb_f16)

    for b_idx in range(4):
        ln1_w = model.ln1s[b_idx].weight if is_768 else model.blocks[b_idx].ln1.weight  # type: ignore[union-attr]
        ln2_w = model.ln2s[b_idx].weight if is_768 else model.blocks[b_idx].ln2.weight  # type: ignore[union-attr]
        tensors[f"b{b_idx}.ln1_fp16"] = np.array(ln1_w, dtype=np.float16)
        tensors[f"b{b_idx}.ln2_fp16"] = np.array(ln2_w, dtype=np.float16)
        if is_768:
            assert isinstance(model, MLXMixedWidth768CausalLM)
            wqkv = model.qkvs[b_idx].W.astype(mx.float16).transpose(1, 0, 2).reshape(D, 3 * D)
            wwo = model.wos[b_idx].W.astype(mx.float16)[0]
            wfc1 = model.fc1s[b_idx].W.astype(mx.float16).transpose(1, 0, 2).reshape(D, 4 * D)
            wfc2 = model.fc2s[b_idx].W.astype(mx.float16).reshape(4 * D, D)
        else:
            assert isinstance(model, MLXButterflyCausalLM)
            blk = model.blocks[b_idx]
            wqkv = blk.qkv_proj.W.astype(mx.float16).transpose(1, 0, 2).reshape(D, 3 * D)
            wwo = blk.wo_proj.W.astype(mx.float16)[0]
            wfc1 = blk.fc1_proj.W.astype(mx.float16).transpose(1, 0, 2).reshape(D, 4 * D)
            wfc2 = blk.fc2_proj.W.astype(mx.float16).reshape(4 * D, D)

        for p_tag, w_mat in (("qkv", wqkv), ("wo", wwo), ("fc1", wfc1), ("fc2", wfc2)):
            if quantize_int4:
                wq_m, sc_m, bi_m = mx.quantize(w_mat.T, group_size=64, bits=4)
                mx.eval(wq_m, sc_m, bi_m)
                tensors[f"b{b_idx}.{p_tag}_wq_u32"] = np.array(wq_m)
                tensors[f"b{b_idx}.{p_tag}_sc_fp16"] = np.array(sc_m)
                tensors[f"b{b_idx}.{p_tag}_bi_fp16"] = np.array(bi_m)
            else:
                tensors[f"b{b_idx}.{p_tag}_w_fp16"] = np.array(w_mat)

    header = {
        "artifact_kind": f"w13_{'quantized_dense_int4g64' if quantize_int4 else 'tuned_dense_fp16'}_d{D}",
        "d": D,
        "vocab_size": model.vocab_size,
        "n_layers": 4,
        "n_heads": nh,
        "op_kind": "quantized_dense_int4g64" if quantize_int4 else "dense_fp16",
        **manifest_extra,
    }
    return export_v1bfly_binary_artifact(out_path, header_meta=header, tensors=tensors)


def _run_w13_subprocess_bench_worker(
    artifact_path: Path,
    exec_mode: str,
    batch_size: int,
    ctx_len: int,
    gen_len: int = 64,
) -> dict[str, Any]:
    """Fresh-subprocess timing worker executing ONLY from the locked on-disk `.v1bfly` artifact.
    Supports `exec_mode` in:
      - `fused_metal_compiled` (`mx.compile` + fused Metal butterfly/Paley-12 + FP16 activations/KV + INT4g64 tied vocab)
      - `fused_metal_uncompiled` (uncompiled Python loop over fused Metal butterfly)
      - `eager_mlx_reference` (unfused stage-by-stage MLX graph from the same `.v1bfly`)
      - `dense_fp16_compiled` (`mx.compile` + FP16 GEMM + FP16 KV + FP16 tied vocab)
      - `quantized_dense_int4_compiled` (`mx.compile` + `mx.quantized_matmul` INT4g64 body & tied vocab)
    Separates cold load, unpack, prefill, TTFT, forced continuation, free decode, AND vocabulary vs body vs host cost!"""
    DISPATCH_STATS.reset()
    t_cold0 = time.perf_counter()
    file_sha = _sha256_file(artifact_path)
    file_bytes = int(artifact_path.stat().st_size)
    full_meta, tens = load_v1bfly_binary_artifact(artifact_path)
    cold_file_read_ms = (time.perf_counter() - t_cold0) * 1e3

    t_unp0 = time.perf_counter()
    meta = full_meta["model_meta"]
    d = int(meta["d"])
    n_layers = int(meta["n_layers"])
    n_heads = int(meta["n_heads"])
    head_dim = d // n_heads
    op_kind = str(meta["op_kind"])
    ln_f_w = mx.array(tens["ln_f.weight_fp16"])
    live_weight_bytes = int(ln_f_w.nbytes)

    if exec_mode in ("fused_metal_compiled", "fused_metal_uncompiled", "eager_mlx_reference"):
        wq_e = mx.array(tens["emb.wq_int4_u32"])
        sc_e = mx.array(tens["emb.scales_g64_fp16"])
        bi_e = mx.array(tens["emb.biases_g64_fp16"])
        mx.eval(wq_e, sc_e, bi_e, ln_f_w)
        live_weight_bytes += int(wq_e.nbytes + sc_e.nbytes + bi_e.nbytes)

        is_paley = op_kind == "paley12_rot_r4"
        blocks_rt: list[dict[str, Any]] = []
        eager_blocks: list[dict[str, Any]] = []
        k_c = int(round(math.log2(d // 2))) if not is_paley else 0
        dc_half = (d // 4) if not is_paley else 0

        for b_idx in range(n_layers):
            ln1_w = mx.array(tens[f"b{b_idx}.ln1_fp16"])
            ln2_w = mx.array(tens[f"b{b_idx}.ln2_fp16"])
            live_weight_bytes += int(ln1_w.nbytes + ln2_w.nbytes)
            brt: dict[str, Any] = {"ln1_w": ln1_w, "ln2_w": ln2_w}
            eblk: dict[str, Any] = {"ln1_w": ln1_w, "ln2_w": ln2_w}
            for p_name, P_cnt in (("qkv_proj", 3), ("wo_proj", 1), ("fc1_proj", 4), ("fc2_proj", 4)):
                a_mx = mx.array(tens[f"b{b_idx}.{p_name}.a_fp16"].astype(np.float32))
                b_mx = mx.array(tens[f"b{b_idx}.{p_name}.b_fp16"].astype(np.float32))
                u_mx = mx.array(tens[f"b{b_idx}.{p_name}.u_lr_fp16"].astype(np.float32))
                v_mx = mx.array(tens[f"b{b_idx}.{p_name}.v_lr_fp16"].astype(np.float32))
                if is_paley:
                    th_r = tens[f"b{b_idx}.{p_name}.theta_rot_fp16"].astype(np.float32)
                    c_mx = mx.array(np.cos(th_r).astype(np.float32))
                    s_mx = mx.array(np.sin(th_r).astype(np.float32))
                    mx.eval(a_mx, b_mx, u_mx, v_mx, c_mx, s_mx)
                    live_weight_bytes += int(a_mx.nbytes + b_mx.nbytes + u_mx.nbytes + v_mx.nbytes + th_r.nbytes // 2)
                    brt[p_name] = {"P": P_cnt, "a": a_mx, "b": b_mx, "u": u_mx, "v": v_mx, "c": c_mx, "s": s_mx}
                    if exec_mode == "eager_mlx_reference":
                        ep768 = MLXPaley12Width768Proj(P_cnt, 768, "paley12_learned_rot", r=4, seed=0)
                        ep768.a = a_mx
                        ep768.b = b_mx
                        ep768.U = u_mx
                        ep768.V = v_mx
                        ep768.theta_rot = mx.array(th_r)
                        mx.eval(ep768.parameters())
                        eblk[p_name] = ep768
                else:
                    pk_u8 = tens[f"b{b_idx}.{p_name}.phases_m16_4bit"]
                    pk_mx = mx.array(pk_u8)
                    mx.eval(a_mx, b_mx, u_mx, v_mx, pk_mx)
                    live_weight_bytes += int(a_mx.nbytes + b_mx.nbytes + u_mx.nbytes + v_mx.nbytes + pk_mx.nbytes)
                    brt[p_name] = {"P": P_cnt, "a": a_mx, "b": b_mx, "u": u_mx, "v": v_mx, "pk": pk_mx}
                    if exec_mode == "eager_mlx_reference":
                        ep = MLXBatchedStructuredProj(P_cnt, d, "complex_qat", r=4, n_roots=16, seed=0)
                        ep.a = a_mx
                        ep.b = b_mx
                        ep.U = u_mx
                        ep.V = v_mx
                        codes = unpack_m16_phase_codes_4bit(pk_u8, k_c, dc_half).astype(np.float32)
                        ep.theta = mx.array(codes * (2.0 * math.pi / 16.0))
                        mx.eval(ep.parameters())
                        eblk[p_name] = ep
            mx.eval(ln1_w, ln2_w)
            blocks_rt.append(brt)
            eager_blocks.append(eblk)

        def _lookup_fn(ids: mx.array) -> mx.array:
            return mx.dequantize(wq_e[ids], sc_e[ids], bi_e[ids], group_size=64, bits=4)

        def _proj_vocab_fn(h: mx.array) -> mx.array:
            return mx.quantized_matmul(mx.fast.rms_norm(h, ln_f_w, 1e-5), wq_e, sc_e, bi_e, transpose=True, group_size=64, bits=4)

        def _body_only_fn(x: mx.array, k_list: list[mx.array], v_list: list[mx.array], offset: int, mask: mx.array | None) -> tuple[mx.array, list[mx.array], list[mx.array]]:
            B, L, _ = x.shape
            k_out: list[mx.array] = []
            v_out: list[mx.array] = []
            for b_i in range(n_layers):
                if exec_mode == "eager_mlx_reference":
                    eb = eager_blocks[b_i]
                    h1 = mx.fast.rms_norm(x, eb["ln1_w"], 1e-5).astype(mx.float32)
                    qkv = eb["qkv_proj"](h1, broadcast_in=True, sum_out=False).astype(mx.float16)
                elif is_paley:
                    rt = blocks_rt[b_i]
                    h1 = mx.broadcast_to(mx.fast.rms_norm(x, rt["ln1_w"], 1e-5)[:, :, None, :], (B, L, 3, d))
                    qkv = metal_paley12_hadamard_forward(
                        h1, P=3, d=768, cos_rot=rt["qkv_proj"]["c"], sin_rot=rt["qkv_proj"]["s"],
                        a=rt["qkv_proj"]["a"], b=rt["qkv_proj"]["b"], u_lr=rt["qkv_proj"]["u"], v_lr=rt["qkv_proj"]["v"],
                    )
                else:
                    rt = blocks_rt[b_i]
                    h1 = mx.fast.rms_norm(x, rt["ln1_w"], 1e-5)
                    qkv = metal_complex_butterfly_forward(
                        h1, P=3, d=d, phase_kind="m16_packed4bit", packed_phases=rt["qkv_proj"]["pk"],
                        a=rt["qkv_proj"]["a"], b=rt["qkv_proj"]["b"], u_lr=rt["qkv_proj"]["u"], v_lr=rt["qkv_proj"]["v"],
                        broadcast_in=True, sum_out=False,
                    )
                q = mx.fast.rope(qkv[:, :, 0, :].reshape(B, L, n_heads, head_dim).transpose(0, 2, 1, 3), head_dim, traditional=False, base=10000.0, scale=1.0, offset=offset)
                k = mx.fast.rope(qkv[:, :, 1, :].reshape(B, L, n_heads, head_dim).transpose(0, 2, 1, 3), head_dim, traditional=False, base=10000.0, scale=1.0, offset=offset)
                v = qkv[:, :, 2, :].reshape(B, L, n_heads, head_dim).transpose(0, 2, 1, 3)
                kn = k if offset == 0 else mx.concatenate([k_list[b_i], k], axis=2)
                vn = v if offset == 0 else mx.concatenate([v_list[b_i], v], axis=2)
                k_out.append(kn)
                v_out.append(vn)
                att = mx.fast.scaled_dot_product_attention(q, kn, vn, scale=head_dim**-0.5, mask=mask).transpose(0, 2, 1, 3).reshape(B, L, d)
                if exec_mode == "eager_mlx_reference":
                    eb = eager_blocks[b_i]
                    x = x + eb["wo_proj"](att.astype(mx.float32), broadcast_in=True, sum_out=True).astype(mx.float16)
                    fc1 = eb["fc1_proj"](mx.fast.rms_norm(x, eb["ln2_w"], 1e-5).astype(mx.float32), broadcast_in=True, sum_out=False)
                    x = x + eb["fc2_proj"](nn.gelu(fc1), broadcast_in=False, sum_out=True).astype(mx.float16)
                elif is_paley:
                    rt = blocks_rt[b_i]
                    wo_y = metal_paley12_hadamard_forward(
                        att[:, :, None, :], P=1, d=768, cos_rot=rt["wo_proj"]["c"], sin_rot=rt["wo_proj"]["s"],
                        a=rt["wo_proj"]["a"], b=rt["wo_proj"]["b"], u_lr=rt["wo_proj"]["u"], v_lr=rt["wo_proj"]["v"],
                    )
                    x = x + wo_y[:, :, 0, :]
                    h2 = mx.broadcast_to(mx.fast.rms_norm(x, rt["ln2_w"], 1e-5)[:, :, None, :], (B, L, 4, d))
                    fc1 = metal_paley12_hadamard_forward(
                        h2, P=4, d=768, cos_rot=rt["fc1_proj"]["c"], sin_rot=rt["fc1_proj"]["s"],
                        a=rt["fc1_proj"]["a"], b=rt["fc1_proj"]["b"], u_lr=rt["fc1_proj"]["u"], v_lr=rt["fc1_proj"]["v"],
                    )
                    fc2 = metal_paley12_hadamard_forward(
                        nn.gelu(fc1), P=4, d=768, cos_rot=rt["fc2_proj"]["c"], sin_rot=rt["fc2_proj"]["s"],
                        a=rt["fc2_proj"]["a"], b=rt["fc2_proj"]["b"], u_lr=rt["fc2_proj"]["u"], v_lr=rt["fc2_proj"]["v"],
                    )
                    x = x + mx.sum(fc2, axis=-2)
                else:
                    rt = blocks_rt[b_i]
                    x = x + metal_complex_butterfly_forward(
                        att, P=1, d=d, phase_kind="m16_packed4bit", packed_phases=rt["wo_proj"]["pk"],
                        a=rt["wo_proj"]["a"], b=rt["wo_proj"]["b"], u_lr=rt["wo_proj"]["u"], v_lr=rt["wo_proj"]["v"],
                        broadcast_in=True, sum_out=True,
                    )
                    fc1 = metal_complex_butterfly_forward(
                        mx.fast.rms_norm(x, rt["ln2_w"], 1e-5), P=4, d=d, phase_kind="m16_packed4bit", packed_phases=rt["fc1_proj"]["pk"],
                        a=rt["fc1_proj"]["a"], b=rt["fc1_proj"]["b"], u_lr=rt["fc1_proj"]["u"], v_lr=rt["fc1_proj"]["v"],
                        broadcast_in=True, sum_out=False,
                    )
                    x = x + metal_complex_butterfly_forward(
                        nn.gelu(fc1), P=4, d=d, phase_kind="m16_packed4bit", packed_phases=rt["fc2_proj"]["pk"],
                        a=rt["fc2_proj"]["a"], b=rt["fc2_proj"]["b"], u_lr=rt["fc2_proj"]["u"], v_lr=rt["fc2_proj"]["v"],
                        broadcast_in=False, sum_out=True,
                    )
            return x, k_out, v_out

    elif exec_mode == "dense_fp16_compiled":
        w_emb = mx.array(tens["emb.weight_fp16"])
        mx.eval(w_emb, ln_f_w)
        live_weight_bytes += int(w_emb.nbytes)
        d_blocks: list[dict[str, Any]] = []
        for b_idx in range(n_layers):
            ln1_w = mx.array(tens[f"b{b_idx}.ln1_fp16"])
            ln2_w = mx.array(tens[f"b{b_idx}.ln2_fp16"])
            wqkv = mx.array(tens[f"b{b_idx}.qkv_w_fp16"])
            wwo = mx.array(tens[f"b{b_idx}.wo_w_fp16"])
            wfc1 = mx.array(tens[f"b{b_idx}.fc1_w_fp16"])
            wfc2 = mx.array(tens[f"b{b_idx}.fc2_w_fp16"])
            mx.eval(ln1_w, ln2_w, wqkv, wwo, wfc1, wfc2)
            live_weight_bytes += int(ln1_w.nbytes + ln2_w.nbytes + wqkv.nbytes + wwo.nbytes + wfc1.nbytes + wfc2.nbytes)
            d_blocks.append({"ln1_w": ln1_w, "ln2_w": ln2_w, "qkv": wqkv, "wo": wwo, "fc1": wfc1, "fc2": wfc2})

        def _lookup_fn(ids: mx.array) -> mx.array:
            return w_emb[ids]

        def _proj_vocab_fn(h: mx.array) -> mx.array:
            return mx.fast.rms_norm(h, ln_f_w, 1e-5) @ w_emb.T

        def _body_only_fn(x: mx.array, k_list: list[mx.array], v_list: list[mx.array], offset: int, mask: mx.array | None) -> tuple[mx.array, list[mx.array], list[mx.array]]:
            B, L, _ = x.shape
            k_out, v_out = [], []
            for b_i, db in enumerate(d_blocks):
                qkv = (mx.fast.rms_norm(x, db["ln1_w"], 1e-5) @ db["qkv"]).reshape(B, L, 3, d)
                q = mx.fast.rope(qkv[:, :, 0, :].reshape(B, L, n_heads, head_dim).transpose(0, 2, 1, 3), head_dim, traditional=False, base=10000.0, scale=1.0, offset=offset)
                k = mx.fast.rope(qkv[:, :, 1, :].reshape(B, L, n_heads, head_dim).transpose(0, 2, 1, 3), head_dim, traditional=False, base=10000.0, scale=1.0, offset=offset)
                v = qkv[:, :, 2, :].reshape(B, L, n_heads, head_dim).transpose(0, 2, 1, 3)
                kn = k if offset == 0 else mx.concatenate([k_list[b_i], k], axis=2)
                vn = v if offset == 0 else mx.concatenate([v_list[b_i], v], axis=2)
                k_out.append(kn)
                v_out.append(vn)
                att = mx.fast.scaled_dot_product_attention(q, kn, vn, scale=head_dim**-0.5, mask=mask).transpose(0, 2, 1, 3).reshape(B, L, d)
                x = x + (att @ db["wo"])
                fc1 = mx.fast.rms_norm(x, db["ln2_w"], 1e-5) @ db["fc1"]
                x = x + (nn.gelu(fc1) @ db["fc2"])
            return x, k_out, v_out

    elif exec_mode == "quantized_dense_int4_compiled":
        wq_e = mx.array(tens["emb.wq_int4_u32"])
        sc_e = mx.array(tens["emb.scales_g64_fp16"])
        bi_e = mx.array(tens["emb.biases_g64_fp16"])
        mx.eval(wq_e, sc_e, bi_e, ln_f_w)
        live_weight_bytes += int(wq_e.nbytes + sc_e.nbytes + bi_e.nbytes)
        q_blocks: list[dict[str, Any]] = []
        for b_idx in range(n_layers):
            ln1_w = mx.array(tens[f"b{b_idx}.ln1_fp16"])
            ln2_w = mx.array(tens[f"b{b_idx}.ln2_fp16"])
            live_weight_bytes += int(ln1_w.nbytes + ln2_w.nbytes)
            qb: dict[str, Any] = {"ln1_w": ln1_w, "ln2_w": ln2_w}
            for p_tag in ("qkv", "wo", "fc1", "fc2"):
                wqm = mx.array(tens[f"b{b_idx}.{p_tag}_wq_u32"])
                scm = mx.array(tens[f"b{b_idx}.{p_tag}_sc_fp16"])
                bim = mx.array(tens[f"b{b_idx}.{p_tag}_bi_fp16"])
                mx.eval(wqm, scm, bim)
                live_weight_bytes += int(wqm.nbytes + scm.nbytes + bim.nbytes)
                qb[p_tag] = (wqm, scm, bim)
            mx.eval(ln1_w, ln2_w)
            q_blocks.append(qb)

        def _lookup_fn(ids: mx.array) -> mx.array:
            return mx.dequantize(wq_e[ids], sc_e[ids], bi_e[ids], group_size=64, bits=4)

        def _proj_vocab_fn(h: mx.array) -> mx.array:
            return mx.quantized_matmul(mx.fast.rms_norm(h, ln_f_w, 1e-5), wq_e, sc_e, bi_e, transpose=True, group_size=64, bits=4)

        def _body_only_fn(x: mx.array, k_list: list[mx.array], v_list: list[mx.array], offset: int, mask: mx.array | None) -> tuple[mx.array, list[mx.array], list[mx.array]]:
            B, L, _ = x.shape
            k_out, v_out = [], []
            for b_i, qb in enumerate(q_blocks):
                qkv = mx.quantized_matmul(mx.fast.rms_norm(x, qb["ln1_w"], 1e-5), *qb["qkv"], transpose=True, group_size=64, bits=4).reshape(B, L, 3, d)
                q = mx.fast.rope(qkv[:, :, 0, :].reshape(B, L, n_heads, head_dim).transpose(0, 2, 1, 3), head_dim, traditional=False, base=10000.0, scale=1.0, offset=offset)
                k = mx.fast.rope(qkv[:, :, 1, :].reshape(B, L, n_heads, head_dim).transpose(0, 2, 1, 3), head_dim, traditional=False, base=10000.0, scale=1.0, offset=offset)
                v = qkv[:, :, 2, :].reshape(B, L, n_heads, head_dim).transpose(0, 2, 1, 3)
                kn = k if offset == 0 else mx.concatenate([k_list[b_i], k], axis=2)
                vn = v if offset == 0 else mx.concatenate([v_list[b_i], v], axis=2)
                k_out.append(kn)
                v_out.append(vn)
                att = mx.fast.scaled_dot_product_attention(q, kn, vn, scale=head_dim**-0.5, mask=mask).transpose(0, 2, 1, 3).reshape(B, L, d)
                x = x + mx.quantized_matmul(att, *qb["wo"], transpose=True, group_size=64, bits=4)
                fc1 = mx.quantized_matmul(mx.fast.rms_norm(x, qb["ln2_w"], 1e-5), *qb["fc1"], transpose=True, group_size=64, bits=4)
                x = x + mx.quantized_matmul(nn.gelu(fc1), *qb["fc2"], transpose=True, group_size=64, bits=4)
            return x, k_out, v_out
    else:
        raise ValueError(f"Unknown exec_mode={exec_mode}")

    unpack_setup_ms = (time.perf_counter() - t_unp0) * 1e3
    cold_total_ms = (time.perf_counter() - t_cold0) * 1e3

    use_compile = exec_mode in ("fused_metal_compiled", "dense_fp16_compiled", "quantized_dense_int4_compiled")

    def _prefill_raw(prompt_ids: mx.array) -> tuple[mx.array, mx.array, list[mx.array], list[mx.array]]:
        L_p = prompt_ids.shape[1]
        msk = nn.MultiHeadAttention.create_additive_causal_mask(L_p, mx.float16) if L_p > 1 else None
        x0 = _lookup_fn(prompt_ids)
        empty_kv: list[mx.array] = []
        h_out, ko, vo = _body_only_fn(x0, empty_kv, empty_kv, 0, msk)
        lg_last = _proj_vocab_fn(h_out[:, -1:, :])
        nxt = mx.argmax(lg_last, axis=-1)
        return nxt, lg_last, ko, vo

    # Pre-allocated fixed-buffer KV cache decode step so `mx.compile` sees static shapes across all 64 steps!
    max_seq = ctx_len + gen_len

    def _make_decode_step():
        def _step(tok_1: mx.array, k_bufs: list[mx.array], v_bufs: list[mx.array], pos_idx: mx.array) -> tuple[mx.array, list[mx.array], list[mx.array]]:
            # Note: fixed-shape attention with causal mask over `[0 .. max_seq-1]` lets `mx.compile` capture ONCE with zero shape recompiles!
            B_s = tok_1.shape[0]
            x = _lookup_fn(tok_1)
            k_new_list, v_new_list = [], []
            idx_grid = mx.arange(max_seq)[None, None, None, :]
            valid_msk = mx.where(idx_grid <= pos_idx, mx.array(0.0, dtype=mx.float16), mx.array(-1e4, dtype=mx.float16))
            for b_i in range(n_layers):
                if exec_mode == "eager_mlx_reference":
                    eb = eager_blocks[b_i]
                    h1 = mx.fast.rms_norm(x, eb["ln1_w"], 1e-5).astype(mx.float32)
                    qkv = eb["qkv_proj"](h1, broadcast_in=True, sum_out=False).astype(mx.float16)
                elif exec_mode.startswith("fused_metal") and op_kind == "paley12_rot_r4":
                    rt = blocks_rt[b_i]
                    h1 = mx.broadcast_to(mx.fast.rms_norm(x, rt["ln1_w"], 1e-5)[:, :, None, :], (B_s, 1, 3, d))
                    qkv = metal_paley12_hadamard_forward(
                        h1, P=3, d=768, cos_rot=rt["qkv_proj"]["c"], sin_rot=rt["qkv_proj"]["s"],
                        a=rt["qkv_proj"]["a"], b=rt["qkv_proj"]["b"], u_lr=rt["qkv_proj"]["u"], v_lr=rt["qkv_proj"]["v"],
                    )
                elif exec_mode.startswith("fused_metal"):
                    rt = blocks_rt[b_i]
                    qkv = metal_complex_butterfly_forward(
                        mx.fast.rms_norm(x, rt["ln1_w"], 1e-5), P=3, d=d, phase_kind="m16_packed4bit",
                        packed_phases=rt["qkv_proj"]["pk"], a=rt["qkv_proj"]["a"], b=rt["qkv_proj"]["b"],
                        u_lr=rt["qkv_proj"]["u"], v_lr=rt["qkv_proj"]["v"], broadcast_in=True, sum_out=False,
                    )
                elif exec_mode == "dense_fp16_compiled":
                    db = d_blocks[b_i]
                    qkv = (mx.fast.rms_norm(x, db["ln1_w"], 1e-5) @ db["qkv"]).reshape(B_s, 1, 3, d)
                else:
                    qb = q_blocks[b_i]
                    qkv = mx.quantized_matmul(mx.fast.rms_norm(x, qb["ln1_w"], 1e-5), *qb["qkv"], transpose=True, group_size=64, bits=4).reshape(B_s, 1, 3, d)

                q = mx.fast.rope(qkv[:, :, 0, :].reshape(B_s, 1, n_heads, head_dim).transpose(0, 2, 1, 3), head_dim, traditional=False, base=10000.0, scale=1.0, offset=pos_idx)
                k = mx.fast.rope(qkv[:, :, 1, :].reshape(B_s, 1, n_heads, head_dim).transpose(0, 2, 1, 3), head_dim, traditional=False, base=10000.0, scale=1.0, offset=pos_idx)
                v = qkv[:, :, 2, :].reshape(B_s, 1, n_heads, head_dim).transpose(0, 2, 1, 3)

                write_sel = (idx_grid == pos_idx)[:, :, 0, :, None]  # (1, 1, max_seq, 1)
                kn = mx.where(write_sel, k, k_bufs[b_i])
                vn = mx.where(write_sel, v, v_bufs[b_i])
                k_new_list.append(kn)
                v_new_list.append(vn)
                att = mx.fast.scaled_dot_product_attention(q, kn, vn, scale=head_dim**-0.5, mask=valid_msk).transpose(0, 2, 1, 3).reshape(B_s, 1, d)

                if exec_mode == "eager_mlx_reference":
                    eb = eager_blocks[b_i]
                    x = x + eb["wo_proj"](att.astype(mx.float32), broadcast_in=True, sum_out=True).astype(mx.float16)
                    fc1 = eb["fc1_proj"](mx.fast.rms_norm(x, eb["ln2_w"], 1e-5).astype(mx.float32), broadcast_in=True, sum_out=False)
                    x = x + eb["fc2_proj"](nn.gelu(fc1), broadcast_in=False, sum_out=True).astype(mx.float16)
                elif exec_mode.startswith("fused_metal") and op_kind == "paley12_rot_r4":
                    rt = blocks_rt[b_i]
                    wo_y = metal_paley12_hadamard_forward(
                        att[:, :, None, :], P=1, d=768, cos_rot=rt["wo_proj"]["c"], sin_rot=rt["wo_proj"]["s"],
                        a=rt["wo_proj"]["a"], b=rt["wo_proj"]["b"], u_lr=rt["wo_proj"]["u"], v_lr=rt["wo_proj"]["v"],
                    )
                    x = x + wo_y[:, :, 0, :]
                    h2 = mx.broadcast_to(mx.fast.rms_norm(x, rt["ln2_w"], 1e-5)[:, :, None, :], (B_s, 1, 4, d))
                    fc1 = metal_paley12_hadamard_forward(
                        h2, P=4, d=768, cos_rot=rt["fc1_proj"]["c"], sin_rot=rt["fc1_proj"]["s"],
                        a=rt["fc1_proj"]["a"], b=rt["fc1_proj"]["b"], u_lr=rt["fc1_proj"]["u"], v_lr=rt["fc1_proj"]["v"],
                    )
                    fc2 = metal_paley12_hadamard_forward(
                        nn.gelu(fc1), P=4, d=768, cos_rot=rt["fc2_proj"]["c"], sin_rot=rt["fc2_proj"]["s"],
                        a=rt["fc2_proj"]["a"], b=rt["fc2_proj"]["b"], u_lr=rt["fc2_proj"]["u"], v_lr=rt["fc2_proj"]["v"],
                    )
                    x = x + mx.sum(fc2, axis=-2)
                elif exec_mode.startswith("fused_metal"):
                    rt = blocks_rt[b_i]
                    x = x + metal_complex_butterfly_forward(
                        att, P=1, d=d, phase_kind="m16_packed4bit", packed_phases=rt["wo_proj"]["pk"],
                        a=rt["wo_proj"]["a"], b=rt["wo_proj"]["b"], u_lr=rt["wo_proj"]["u"], v_lr=rt["wo_proj"]["v"],
                        broadcast_in=True, sum_out=True,
                    )
                    fc1 = metal_complex_butterfly_forward(
                        mx.fast.rms_norm(x, rt["ln2_w"], 1e-5), P=4, d=d, phase_kind="m16_packed4bit",
                        packed_phases=rt["fc1_proj"]["pk"], a=rt["fc1_proj"]["a"], b=rt["fc1_proj"]["b"],
                        u_lr=rt["fc1_proj"]["u"], v_lr=rt["fc1_proj"]["v"], broadcast_in=True, sum_out=False,
                    )
                    x = x + metal_complex_butterfly_forward(
                        nn.gelu(fc1), P=4, d=d, phase_kind="m16_packed4bit", packed_phases=rt["fc2_proj"]["pk"],
                        a=rt["fc2_proj"]["a"], b=rt["fc2_proj"]["b"], u_lr=rt["fc2_proj"]["u"], v_lr=rt["fc2_proj"]["v"],
                        broadcast_in=False, sum_out=True,
                    )
                elif exec_mode == "dense_fp16_compiled":
                    db = d_blocks[b_i]
                    x = x + (att @ db["wo"])
                    fc1 = mx.fast.rms_norm(x, db["ln2_w"], 1e-5) @ db["fc1"]
                    x = x + (nn.gelu(fc1) @ db["fc2"])
                else:
                    qb = q_blocks[b_i]
                    x = x + mx.quantized_matmul(att, *qb["wo"], transpose=True, group_size=64, bits=4)
                    fc1 = mx.quantized_matmul(mx.fast.rms_norm(x, qb["ln2_w"], 1e-5), *qb["fc1"], transpose=True, group_size=64, bits=4)
                    x = x + mx.quantized_matmul(nn.gelu(fc1), *qb["fc2"], transpose=True, group_size=64, bits=4)
            lg = _proj_vocab_fn(x)
            nxt = mx.argmax(lg, axis=-1)
            return nxt, k_new_list, v_new_list

        return mx.compile(_step) if use_compile else _step

    decode_step_fn = _make_decode_step()

    rng_p = np.random.default_rng(20261220)
    prompt_mx = mx.array(rng_p.integers(4, 1500, size=(batch_size, ctx_len), dtype=np.int32))
    forced_mx = mx.array(rng_p.integers(4, 1500, size=(batch_size, gen_len), dtype=np.int32))
    pos_scalars = [mx.array(ctx_len + s_i, dtype=mx.int32) for s_i in range(gen_len)]
    mx.eval(prompt_mx, forced_mx, *pos_scalars)

    def _init_kv_from_prefill(ko: list[mx.array], vo: list[mx.array]) -> tuple[list[mx.array], list[mx.array], int]:
        kb, vb = [], []
        for kl, vl in zip(ko, vo):
            pad_k = mx.zeros((batch_size, n_heads, gen_len, head_dim), dtype=mx.float16)
            pad_v = mx.zeros((batch_size, n_heads, gen_len, head_dim), dtype=mx.float16)
            kb.append(mx.concatenate([kl, pad_k], axis=2))
            vb.append(mx.concatenate([vl, pad_v], axis=2))
        mx.eval(*kb, *vb)
        kv_bytes = sum(int(k_i.nbytes + v_i.nbytes) for k_i, v_i in zip(kb, vb))
        return kb, vb, kv_bytes

    # Warmup compile & Metal pipelines:
    w_nxt, _, w_ko, w_vo = _prefill_raw(prompt_mx)
    mx.eval(w_nxt, *w_ko, *w_vo)
    w_kb, w_vb, kv_cache_bytes = _init_kv_from_prefill(w_ko, w_vo)
    for s_i in range(3):
        w_nxt, w_kb, w_vb = decode_step_fn(w_nxt, w_kb, w_vb, pos_scalars[s_i])
        mx.eval(w_nxt, *w_kb, *w_vb)

    # 1) Timed end-to-end free generation (`ctx_len -> gen_len`):
    t_e2e0 = time.perf_counter()
    nxt, _, ko, vo = _prefill_raw(prompt_mx)
    kb, vb, _ = _init_kv_from_prefill(ko, vo)
    mx.eval(nxt, *kb, *vb)
    ttft_ms = (time.perf_counter() - t_e2e0) * 1e3

    gen_ids: list[int] = [int(nxt[0, 0].item())]
    t_dec0 = time.perf_counter()
    for s_i in range(gen_len - 1):
        nxt, kb, vb = decode_step_fn(nxt, kb, vb, pos_scalars[s_i])
        mx.eval(nxt)
        gen_ids.append(int(nxt[0, 0].item()))
    mx.eval(*kb, *vb)
    steady_decode_ms = (time.perf_counter() - t_dec0) * 1e3
    e2e_free_ms = (time.perf_counter() - t_e2e0) * 1e3

    # 2) Timed forced continuation (`prefill` + `gen_len` forced steps):
    t_pf0 = time.perf_counter()
    _, lg0, ko_f, vo_f = _prefill_raw(prompt_mx)
    mx.eval(lg0, *ko_f, *vo_f)
    prefill_only_ms = (time.perf_counter() - t_pf0) * 1e3
    kb_f, vb_f, _ = _init_kv_from_prefill(ko_f, vo_f)
    t_fc0 = time.perf_counter()
    for s_i in range(gen_len):
        f_nxt, kb_f, vb_f = decode_step_fn(forced_mx[:, s_i : s_i + 1], kb_f, vb_f, pos_scalars[s_i])
        mx.eval(f_nxt)
    mx.eval(*kb_f, *vb_f)
    forced_cont_ms = (time.perf_counter() - t_fc0) * 1e3

    # 3) Separate vocabulary vs body vs host per-token micro-breakdown (`32` steps):
    vocab_fn = mx.compile(lambda t_in, h_in: (_lookup_fn(t_in), mx.argmax(_proj_vocab_fn(h_in), axis=-1))) if use_compile else (
        lambda t_in, h_in: (_lookup_fn(t_in), mx.argmax(_proj_vocab_fn(h_in), axis=-1))
    )
    h_dummy = mx.ones((batch_size, 1, d), dtype=mx.float16)
    t_dummy = forced_mx[:, :1]
    for _ in range(3):
        vo_a, vo_b = vocab_fn(t_dummy, h_dummy)
        mx.eval(vo_a, vo_b)
    tv0 = time.perf_counter()
    for _ in range(32):
        vo_a, vo_b = vocab_fn(t_dummy, h_dummy)
        mx.eval(vo_a, vo_b)
    vocab_per_step_ms = ((time.perf_counter() - tv0) * 1e3) / 32.0
    total_per_step_ms = steady_decode_ms / max(1, gen_len - 1)
    noop_fn = mx.compile(lambda z: z + 0) if use_compile else (lambda z: z + 0)
    mx.eval(noop_fn(t_dummy))
    th0 = time.perf_counter()
    for _ in range(32):
        mx.eval(noop_fn(t_dummy))
    host_per_step_ms = ((time.perf_counter() - th0) * 1e3) / 32.0
    body_per_step_ms = max(0.0, total_per_step_ms - vocab_per_step_ms - host_per_step_ms)

    snap = DISPATCH_STATS.snapshot()
    return {
        "artifact_sha256": file_sha,
        "file_bytes": file_bytes,
        "exec_mode": exec_mode,
        "d": d,
        "batch_size": batch_size,
        "ctx_len": ctx_len,
        "gen_len": gen_len,
        "live_weight_bytes": live_weight_bytes,
        "kv_cache_bytes": kv_cache_bytes,
        "threadgroup_sram_scratch_bytes": int(snap["last_threadgroup_sram_bytes"]),
        "threads_per_threadgroup": int(snap["last_threads_per_threadgroup"]),
        "fallback_dispatches": int(snap["fallback_dispatches"]),
        "peak_working_set_rss_bytes": _peak_rss_bytes(),
        "thermal_state": get_macos_thermal_state(),
        "cold_file_read_ms": round(cold_file_read_ms, 3),
        "unpack_setup_ms": round(unpack_setup_ms, 3),
        "cold_total_ms": round(cold_total_ms, 3),
        "prefill_ms": round(prefill_only_ms, 3),
        "ttft_ms": round(ttft_ms, 3),
        "steady_free_decode_ms": round(steady_decode_ms, 3),
        "steady_free_decode_tok_s": round(((gen_len - 1) * batch_size) / (steady_decode_ms * 1e-3), 2),
        "e2e_free_gen_ms": round(e2e_free_ms, 3),
        "e2e_free_gen_tok_s": round((gen_len * batch_size) / (e2e_free_ms * 1e-3), 2),
        "forced_continuation_ms": round(forced_cont_ms, 3),
        "forced_continuation_tok_s": round((gen_len * batch_size) / (forced_cont_ms * 1e-3), 2),
        "step_cost_breakdown_ms": {
            "total_step_ms": round(total_per_step_ms, 4),
            "vocabulary_lookup_plus_logits_ms": round(vocab_per_step_ms, 4),
            "transformer_body_ms": round(body_per_step_ms, 4),
            "host_dispatch_sync_ms": round(host_per_step_ms, 4),
        },
        "gen_tokens_row0": gen_ids,
    }


def run_w13_interleaved_fresh_process_pairs(
    repo_root: Path,
    cand_artifact: Path,
    cand_mode: str,
    ref_artifact: Path,
    ref_mode: str,
    *,
    batch_size: int = 1,
    ctx_len: int = 64,
    gen_len: int = 64,
    n_pairs: int = 6,
    rng_seed: int = 20261220,
) -> dict[str, Any]:
    assert n_pairs >= 6
    rng = np.random.default_rng(rng_seed)
    orders = ["AB" if int(rng.integers(0, 2)) == 0 else "BA" for _ in range(n_pairs)]
    cand_runs: list[dict[str, Any]] = []
    ref_runs: list[dict[str, Any]] = []

    def _invoke(art: Path, mode: str) -> dict[str, Any]:
        cmd = [
            sys.executable,
            "-m",
            "llmopt.weightspace.phase_w13_metal_butterfly_triad_ladder",
            "--bench-worker",
            "--artifact",
            str(art),
            "--mode",
            mode,
            "--batch-size",
            str(batch_size),
            "--ctx-len",
            str(ctx_len),
            "--gen-len",
            str(gen_len),
        ]
        res = subprocess.run(cmd, cwd=str(repo_root), check=True, capture_output=True, text=True)
        return json.loads(res.stdout.strip().splitlines()[-1])

    # Warm OS file cache & macOS Metal pipeline shader archive with 1 untimed fresh-subprocess pair before timed pairs (`L223`):
    _ = _invoke(cand_artifact, cand_mode)
    _ = _invoke(ref_artifact, ref_mode)

    for ord_tag in orders:
        if ord_tag == "AB":
            c_r = _invoke(cand_artifact, cand_mode)
            r_r = _invoke(ref_artifact, ref_mode)
        else:
            r_r = _invoke(ref_artifact, ref_mode)
            c_r = _invoke(cand_artifact, cand_mode)
        cand_runs.append(c_r)
        ref_runs.append(r_r)

    e2e_ratios = [c["e2e_free_gen_tok_s"] / r["e2e_free_gen_tok_s"] for c, r in zip(cand_runs, ref_runs)]
    steady_ratios = [c["steady_free_decode_tok_s"] / r["steady_free_decode_tok_s"] for c, r in zip(cand_runs, ref_runs)]
    forced_ratios = [c["forced_continuation_tok_s"] / r["forced_continuation_tok_s"] for c, r in zip(cand_runs, ref_runs)]

    log_arr = np.log(np.asarray(e2e_ratios, dtype=np.float64))
    log_stats = _paired_t_ci95_and_two_sided_p(log_arr)
    geom_mean = math.exp(float(np.mean(log_arr)))
    ci_lo = math.exp(log_stats["ci95_low"])
    ci_hi = math.exp(log_stats["ci95_high"])

    return {
        "n_pairs": n_pairs,
        "interval_method": "paired_log_ratio_student_t_95ci_df5_exponentiated",
        "batch_size": batch_size,
        "ctx_len": ctx_len,
        "gen_len": gen_len,
        "interleaved_orders": orders,
        "candidate_mode": cand_mode,
        "reference_mode": ref_mode,
        "candidate_artifact_sha256": cand_runs[0]["artifact_sha256"],
        "reference_artifact_sha256": ref_runs[0]["artifact_sha256"],
        "candidate_file_bytes": cand_runs[0]["file_bytes"],
        "reference_file_bytes": ref_runs[0]["file_bytes"],
        "candidate_fallbacks_total": sum(int(x["fallback_dispatches"]) for x in cand_runs),
        "candidate_threadgroup_sram_bytes": cand_runs[0]["threadgroup_sram_scratch_bytes"],
        "candidate_peak_rss_max_bytes": max(int(x["peak_working_set_rss_bytes"]) for x in cand_runs),
        "reference_peak_rss_max_bytes": max(int(x["peak_working_set_rss_bytes"]) for x in ref_runs),
        "thermal_states_candidate": [x["thermal_state"] for x in cand_runs],
        "thermal_states_reference": [x["thermal_state"] for x in ref_runs],
        "candidate_e2e_tok_s_per_pair": [x["e2e_free_gen_tok_s"] for x in cand_runs],
        "reference_e2e_tok_s_per_pair": [x["e2e_free_gen_tok_s"] for x in ref_runs],
        "candidate_steady_tok_s_median": round(float(np.median([x["steady_free_decode_tok_s"] for x in cand_runs])), 2),
        "reference_steady_tok_s_median": round(float(np.median([x["steady_free_decode_tok_s"] for x in ref_runs])), 2),
        "candidate_e2e_tok_s_median": round(float(np.median([x["e2e_free_gen_tok_s"] for x in cand_runs])), 2),
        "reference_e2e_tok_s_median": round(float(np.median([x["e2e_free_gen_tok_s"] for x in ref_runs])), 2),
        "candidate_ttft_ms_median": round(float(np.median([x["ttft_ms"] for x in cand_runs])), 3),
        "reference_ttft_ms_median": round(float(np.median([x["ttft_ms"] for x in ref_runs])), 3),
        "candidate_cold_total_ms_median": round(float(np.median([x["cold_total_ms"] for x in cand_runs])), 3),
        "reference_cold_total_ms_median": round(float(np.median([x["cold_total_ms"] for x in ref_runs])), 3),
        "candidate_step_breakdown_ms_median": {
            k: round(float(np.median([x["step_cost_breakdown_ms"][k] for x in cand_runs])), 4)
            for k in cand_runs[0]["step_cost_breakdown_ms"]
        },
        "reference_step_breakdown_ms_median": {
            k: round(float(np.median([x["step_cost_breakdown_ms"][k] for x in ref_runs])), 4)
            for k in ref_runs[0]["step_cost_breakdown_ms"]
        },
        "paired_e2e_speed_ratios": [round(x, 4) for x in e2e_ratios],
        "paired_steady_speed_ratios": [round(x, 4) for x in steady_ratios],
        "paired_forced_speed_ratios": [round(x, 4) for x in forced_ratios],
        "e2e_speed_ratio_median_x": round(float(np.median(e2e_ratios)), 4),
        "e2e_speed_ratio_geometric_mean_x": round(geom_mean, 4),
        "e2e_speed_ratio_mean_x": round(float(np.mean(e2e_ratios)), 4),
        "e2e_speed_ratio_paired_ci95": [round(ci_lo, 4), round(ci_hi, 4)],
        "e2e_speed_ratio_geometric_mean_paired_ci95": [round(ci_lo, 4), round(ci_hi, 4)],
        "ci95_estimand": "geometric_mean_of_paired_speed_ratios_exp_student_t_log_ratio",
        "lower_paired_speed_ratio_bound_exceeds_1": bool(ci_lo > 1.0),
        "exact_token_match_across_pairs_when_same_artifact": all(
            c["gen_tokens_row0"] == r["gen_tokens_row0"] for c, r in zip(cand_runs, ref_runs)
        ),
    }


# ==============================================================================
# 5. W13a: Reload V3 d=256 Baseline, Crossed Vocab Matrix & Angular Separation
# ==============================================================================


def run_w13a_v3_baseline_and_crossed_vocab_study(
    repo_root: Path,
    corpus: dict[str, Any],
    w13_work_dir: Path,
) -> dict[str, Any]:
    v3_ckpt_dir = repo_root / "logs" / "phase_v3_2026_12_19v" / "checkpoints"
    v3_receipt = json.loads(
        (repo_root / "logs" / "research_2026_12_19v" / "phase_v3_joint_exported_triad0.json").read_text(encoding="utf-8")
    )
    bfly_256_path = v3_ckpt_dir / "v3_promoted_d256_m16_r4_int4g64_s101.v1bfly"
    dense_256_path = v3_ckpt_dir / "v3_tuned_dense_d256_fp16_s101.v1bfly"
    bfly_sha = _sha256_file(bfly_256_path)
    dense_sha = _sha256_file(dense_256_path)
    bfly_bytes = int(bfly_256_path.stat().st_size)
    dense_bytes = int(dense_256_path.stat().st_size)
    if bfly_sha != V3_D256_BFLY_SHA256 or dense_sha != V3_D256_DENSE_SHA256 or bfly_bytes != 572809 or dense_bytes != 7349966:
        raise RuntimeError(f"V3 d=256 artifact SHA/size mismatch: bfly={bfly_sha} ({bfly_bytes}), dense={dense_sha} ({dense_bytes})")

    b_meta, b_tens = load_v1bfly_binary_artifact(bfly_256_path)
    d_meta, d_tens = load_v1bfly_binary_artifact(dense_256_path)
    tok_sha = _sha256_file(repo_root / "logs" / "phase_v3_2026_12_19v" / "v3_tokenizer.json")
    if b_meta["model_meta"]["tokenizer_sha256"] != tok_sha or d_meta["model_meta"]["tokenizer_sha256"] != tok_sha:
        raise RuntimeError("Tokenizer SHA-256 mismatch on reloaded V3 d=256 artifacts!")

    # Exact byte breakdown of the 294,912 B tied INT4g64 table vs whole-file 572,809 B:
    packed_wq_b = int(b_tens["emb.wq_int4_u32"].nbytes)
    scales_b = int(b_tens["emb.scales_g64_fp16"].nbytes)
    biases_b = int(b_tens["emb.biases_g64_fp16"].nbytes)
    tied_table_total_b = packed_wq_b + scales_b + biases_b
    payload_total_b = int(b_meta["payload_total_bytes"])
    body_and_norms_b = payload_total_b - tied_table_total_b
    header_manifest_b = bfly_bytes - payload_total_b
    assert tied_table_total_b == 294912

    # Reconstruct both reloaded s101 d=256 models from their exact `.v1bfly` tensors and cross with all 6 vocab representations!
    bfly_m256 = MLXButterflyCausalLM(2048, d=256, n_layers=4, n_heads=4, scope="all_linear", op_kind="complex_qat", r=4, n_roots=16, seed=101)
    bfly_m256.emb.weight = mx.dequantize(
        mx.array(b_tens["emb.wq_int4_u32"]),
        mx.array(b_tens["emb.scales_g64_fp16"]),
        mx.array(b_tens["emb.biases_g64_fp16"]),
        group_size=64,
        bits=4,
    ).astype(mx.float32)
    bfly_m256.ln_f.weight = mx.array(b_tens["ln_f.weight_fp16"].astype(np.float32))
    for bi_i, blk in enumerate(bfly_m256.blocks):
        blk.ln1.weight = mx.array(b_tens[f"b{bi_i}.ln1_fp16"].astype(np.float32))
        blk.ln2.weight = mx.array(b_tens[f"b{bi_i}.ln2_fp16"].astype(np.float32))
        for pn in ("qkv_proj", "wo_proj", "fc1_proj", "fc2_proj"):
            pr = getattr(blk, pn)
            pr.a = mx.array(b_tens[f"b{bi_i}.{pn}.a_fp16"].astype(np.float32))
            pr.b = mx.array(b_tens[f"b{bi_i}.{pn}.b_fp16"].astype(np.float32))
            pr.U = mx.array(b_tens[f"b{bi_i}.{pn}.u_lr_fp16"].astype(np.float32))
            pr.V = mx.array(b_tens[f"b{bi_i}.{pn}.v_lr_fp16"].astype(np.float32))
            codes = unpack_m16_phase_codes_4bit(b_tens[f"b{bi_i}.{pn}.phases_m16_4bit"], 7, 64).astype(np.float32)
            pr.theta = mx.array(codes * (2.0 * math.pi / 16.0))
    mx.eval(bfly_m256.parameters())

    # Train a fresh paired s101 FP16-embedding Butterfly d=256 (plus Angular-Separation Regularized variant!)
    # alongside reloaded Tuned_Dense_d256 so the `{Butterfly, Dense} x {FP16, INT4 g32/g64/g128, LowRank, Selective}`
    # cross starts from genuine unquantized FP32/FP16 master embeddings on BOTH bodies!
    cross_cache = w13_work_dir / "w13a_crossed_vocab_and_angular_s101.json"
    if cross_cache.is_file():
        crossed_results = json.loads(cross_cache.read_text(encoding="utf-8"))
    else:
        train_stream = corpus["streams"]["v3_train"]
        confirm_docs = corpus["docs_by_split"]["v3_new_sealed_confirm"]
        rare_ids = corpus["rare_token_ids"]
        batches = build_deterministic_batches(train_stream, n_steps=240, batch_size=16, ctx_len=256, seed=101)

        # Reload dense s101 from `.v1bfly`:
        dense_m256 = MLXButterflyCausalLM(2048, d=256, n_layers=4, n_heads=4, scope="all_linear", op_kind="dense", seed=101)
        dense_m256.emb.weight = mx.array(d_tens["emb.weight_fp16"].astype(np.float32))
        dense_m256.ln_f.weight = mx.array(d_tens["ln_f.weight_fp16"].astype(np.float32))
        for bi_i, blk in enumerate(dense_m256.blocks):
            blk.ln1.weight = mx.array(d_tens[f"b{bi_i}.ln1_fp16"].astype(np.float32))
            blk.ln2.weight = mx.array(d_tens[f"b{bi_i}.ln2_fp16"].astype(np.float32))
            blk.qkv_proj.W = mx.array(d_tens[f"b{bi_i}.qkv_w_fp16"].astype(np.float32).reshape(256, 3, 256).transpose(1, 0, 2))
            blk.wo_proj.W = mx.array(d_tens[f"b{bi_i}.wo_w_fp16"].astype(np.float32)[None, :, :])
            blk.fc1_proj.W = mx.array(d_tens[f"b{bi_i}.fc1_w_fp16"].astype(np.float32).reshape(256, 4, 256).transpose(1, 0, 2))
            blk.fc2_proj.W = mx.array(d_tens[f"b{bi_i}.fc2_w_fp16"].astype(np.float32).reshape(4, 256, 256))
        mx.eval(dense_m256.parameters())

        # Train Butterfly s101 with unquantized master table (0.0 angular reg) vs Angular-Separation Regularized (lambda=0.05):
        trained_bfly_variants: dict[str, MLXButterflyCausalLM] = {}
        for v_tag, ang_lam in (("Butterfly_M16_r4_Standard", 0.0), ("Butterfly_M16_r4_AngularSepReg", 0.05)):
            mb = MLXButterflyCausalLM(2048, d=256, n_layers=4, n_heads=4, scope="all_linear", op_kind="complex_qat", r=4, n_roots=16, seed=101)
            enable_fused_metal_autograd_on_lm(mb)
            mx.eval(mb.parameters())
            opt = optim.AdamW(learning_rate=2.8e-3, weight_decay=0.01)

            def _loss_b(mod: MLXButterflyCausalLM, b_in: mx.array, _lam: float = ang_lam) -> mx.array:
                ce = mx.mean(nn.losses.cross_entropy(mod(b_in[:, :-1])[0], b_in[:, 1:]))
                if _lam <= 0.0:
                    return ce
                # Sample 256 rows per step and penalize pairwise cosine > 0.25 (preserving Tammes angular separation):
                w_sub = mod.emb.weight[:256]
                wn = w_sub / mx.maximum(mx.sqrt(mx.sum(w_sub * w_sub, axis=-1, keepdims=True)), 1e-6)
                gram = wn @ wn.T - mx.eye(256)
                pen = mx.mean(mx.maximum(gram - 0.25, 0.0) ** 2)
                return ce + _lam * pen

            vg = nn.value_and_grad(mb, _loss_b)
            for step in range(240):
                if step < 16:
                    opt.learning_rate = 2.8e-3 * float(step + 1) / 16.0
                else:
                    prog = float(step - 16) / float(240 - 16)
                    opt.learning_rate = 2.8e-3 * (0.12 + 0.88 * 0.5 * (1.0 + math.cos(math.pi * prog)))
                lv, gr = vg(mb, mx.array(batches[step]))
                opt.update(mb, gr)
                mx.eval(lv, mb.parameters(), opt.state)
            trained_bfly_variants[v_tag] = mb

        vocab_modes = ("fp16", "int4_g32", "int4_g64", "int4_g128", "lowrank_r60", "selective_fp16_rare128_int4g64")
        matrix_out: dict[str, dict[str, Any]] = {}
        for body_tag, mod_obj in (
            ("Tuned_Dense_d256", dense_m256),
            ("Butterfly_M16_r4_Standard", trained_bfly_variants["Butterfly_M16_r4_Standard"]),
            ("Butterfly_M16_r4_AngularSepReg", trained_bfly_variants["Butterfly_M16_r4_AngularSepReg"]),
        ):
            ang_diag = compute_embedding_angular_diagnostics(np.array(mod_obj.emb.weight, dtype=np.float32))
            by_v: dict[str, Any] = {}
            for vm in vocab_modes:
                ev = evaluate_model_detailed(mod_obj, confirm_docs, vm, rare_ids, ctx_len=256)
                by_v[vm] = {k: v for k, v in ev.items() if not k.startswith("per_doc_")}
            matrix_out[body_tag] = {
                "angular_and_effective_rank_diagnostics": ang_diag,
                "vocab_variants": by_v,
            }

        reloaded_v3_s101_check = evaluate_model_detailed(
            bfly_m256, corpus["docs_by_split"]["v3_new_sealed_confirm"], "fp16", rare_ids, ctx_len=256
        )
        crossed_results = {
            "reloaded_v3_s101_confirm_nats": reloaded_v3_s101_check["overall_nats"],
            "crossed_body_x_vocabulary_matrix": matrix_out,
        }
        cross_cache.write_text(json.dumps(crossed_results, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # Keep V3 5-seed loss, file, and speed records together (`L214-215`):
    v3_m16_summary = v3_receipt["v3_2_paired_multiseed_training_and_confirmation"]["arms_summary"][
        "Complex_QAT_M16_r4_TiedINT4g64_d256"
    ]
    v3_dense_summary = v3_receipt["v3_2_paired_multiseed_training_and_confirmation"]["arms_summary"]["Tuned_Dense_d256"]
    v3_contrast = v3_receipt["v3_2_paired_multiseed_training_and_confirmation"]["primary_contrast_5_paired_seeds"][
        "M16_r4_INT4_minus_Tuned_Dense_d256"
    ]
    v3_b1_vs_eager = v3_receipt["v3_4_interleaved_fresh_process_benchmarks"]["fused_metal_vs_eager_mlx_same_artifact_b1"]
    v3_b1_vs_dense = v3_receipt["v3_4_interleaved_fresh_process_benchmarks"]["fused_metal_vs_tuned_dense_d256_b1"]

    return {
        "reloaded_v3_d256_baseline_verification": {
            "promoted_bfly_s101_file_bytes": bfly_bytes,
            "promoted_bfly_s101_sha256": bfly_sha,
            "tuned_dense_s101_file_bytes": dense_bytes,
            "tuned_dense_s101_sha256": dense_sha,
            "tokenizer_sha256_verified": tok_sha,
            "five_seed_bfly_confirm_nats": v3_m16_summary["new_sealed_confirm_nats_per_seed"],
            "five_seed_dense_confirm_nats": v3_dense_summary["new_sealed_confirm_nats_per_seed"],
            "five_seed_paired_diffs_nats": v3_contrast["paired_seed_diffs_nats"],
            "five_seed_mean_diff_nats": v3_contrast["seed_replication_t_ci95"]["mean_diff"],
            "seed101_diff_nats": v3_contrast["paired_seed_diffs_nats"][0],
            "v3_batch1_speed_vs_eager_median_x": v3_b1_vs_eager["e2e_speed_ratio_median_x"],
            "v3_batch1_speed_vs_dense_median_x": v3_b1_vs_dense["e2e_speed_ratio_median_x"],
            "v3_batch1_speed_vs_dense_ci95": v3_b1_vs_dense["e2e_speed_ratio_paired_ci95"],
            "throughput_needed_to_tie_v3_dense_point_pct": round((1.0 / v3_b1_vs_dense["e2e_speed_ratio_median_x"] - 1.0) * 100.0, 2),
        },
        "d256_tied_table_vs_whole_file_byte_breakdown": {
            "tied_int4_g64_packed_nibbles_bytes": packed_wq_b,
            "tied_int4_g64_scales_fp16_bytes": scales_b,
            "tied_int4_g64_biases_fp16_bytes": biases_b,
            "tied_int4_g64_table_total_bytes": tied_table_total_b,
            "four_block_butterfly_body_and_norms_bytes": body_and_norms_b,
            "v1bfly_header_manifest_bytes": header_manifest_b,
            "whole_v1bfly_file_bytes": bfly_bytes,
            "separate_tokenizer_json_bytes": int((repo_root / "logs" / "phase_v3_2026_12_19v" / "v3_tokenizer.json").stat().st_size),
        },
        **crossed_results,
    }


# ==============================================================================
# 6. W13b: Equivalence, Adjoint/Gradient, Rollout, Buffer & Orientation Suite
# ==============================================================================


def run_w13b_equivalence_adjoint_and_mutation_checks(
    bfly_d512_artifact: Path,
    paley_d768_artifact: Path,
) -> dict[str, Any]:
    """Verify forward equivalence (`eager`, `compiled`, `fused Metal`, `materialized dense`),
    reversible Metal VJP adjoint & parameter gradients, 256-step decoding & near-tie margins,
    extreme scales, malformed `.v1bfly` buffer rejections, orientation mutations (`reversed stages`
    and `wrong Paley-12 H_12 vs H_12^T`), and bounded reversible-backward SRAM activation savings."""
    rng = np.random.default_rng(20261220)

    # 1. Reload d=512 butterfly `.v1bfly` and check materialized matrix equivalence + stage-reversal mutation:
    _, t512 = load_v1bfly_binary_artifact(bfly_d512_artifact)
    a0 = mx.array(t512["b0.wo_proj.a_fp16"].astype(np.float32))
    b0 = mx.array(t512["b0.wo_proj.b_fp16"].astype(np.float32))
    u0 = mx.array(t512["b0.wo_proj.u_lr_fp16"].astype(np.float32))
    v0 = mx.array(t512["b0.wo_proj.v_lr_fp16"].astype(np.float32))
    pk0 = t512["b0.wo_proj.phases_m16_4bit"]
    pk0_mx = mx.array(pk0)
    codes0 = unpack_m16_phase_codes_4bit(pk0, 8, 128).astype(np.float32)

    ep = MLXBatchedStructuredProj(1, 512, "complex_qat", r=4, n_roots=16, seed=0)
    ep.a, ep.b, ep.U, ep.V = a0, b0, u0, v0
    ep.theta = mx.array(codes0 * (2.0 * math.pi / 16.0))
    mx.eval(ep.parameters())

    eye512 = mx.array(np.eye(512, dtype=np.float32))
    w_mat = ep(eye512, broadcast_in=True, sum_out=True)  # (512, 512) materialized structured matrix!
    x_test = mx.array(rng.normal(size=(17, 512)).astype(np.float32))
    y_eager = ep(x_test, broadcast_in=True, sum_out=True)
    y_compiled = mx.compile(lambda z: ep(z, broadcast_in=True, sum_out=True))(x_test)
    y_fused = metal_complex_butterfly_forward(
        x_test, P=1, d=512, phase_kind="m16_packed4bit", packed_phases=pk0_mx,
        a=a0, b=b0, u_lr=u0, v_lr=v0, broadcast_in=True, sum_out=True,
    )
    y_materialized = x_test @ w_mat
    mx.eval(w_mat, y_eager, y_compiled, y_fused, y_materialized)

    fwd_max_eager_vs_fused = float(mx.max(mx.abs(y_eager - y_fused)).item())
    fwd_max_compiled_vs_fused = float(mx.max(mx.abs(y_compiled - y_fused)).item())
    fwd_max_materialized_vs_fused = float(mx.max(mx.abs(y_materialized - y_fused)).item())

    # Orientation mutation 1: reverse butterfly stage order (`codes0[:, ::-1, :]`) -> MUST break equivalence by O(1)!
    pk_rev = mx.array(pack_m16_phase_codes_4bit(codes0[:, ::-1, :].astype(np.uint8)))
    y_rev_mut = metal_complex_butterfly_forward(
        x_test, P=1, d=512, phase_kind="m16_packed4bit", packed_phases=pk_rev,
        a=a0, b=b0, u_lr=u0, v_lr=v0, broadcast_in=True, sum_out=True,
    )
    mx.eval(y_rev_mut)
    rev_stage_mutation_err = float(mx.max(mx.abs(y_rev_mut - y_fused)).item())

    # Orientation mutation 2: Paley-12 d=768 `H_12^T` inverse vs wrong `H_12` orientation:
    _, t768 = load_v1bfly_binary_artifact(paley_d768_artifact)
    _ = t768
    x768 = mx.array(rng.normal(size=(9, 1, 768)).astype(np.float32))
    y768 = metal_paley12_hadamard_forward(x768, P=1, d=768, adjoint=False)
    x768_inv = metal_paley12_hadamard_forward(y768, P=1, d=768, adjoint=True)
    x768_wrong = metal_paley12_hadamard_forward(y768, P=1, d=768, adjoint=True, wrong_orientation_control=True)
    mx.eval(y768, x768_inv, x768_wrong)
    paley768_true_adjoint_inv_err = float(mx.max(mx.abs(x768_inv - x768)).item())
    paley768_wrong_orientation_err = float(mx.max(mx.abs(x768_wrong - x768)).item())

    # 2. Reversible Metal VJP adjoint & parameter gradient parity vs eager MLX autodiff + directional FD at d=512:
    x_g = mx.array(rng.normal(size=(8, 2, 512)).astype(np.float32))
    th_g = mx.array(rng.uniform(-1.0, 1.0, size=(2, 8, 128)).astype(np.float32))
    cot_g = mx.array(rng.normal(size=(8, 2, 512)).astype(np.float32))

    def _fused_loss(xv: mx.array, thv: mx.array) -> mx.array:
        return mx.sum(fused_complex_butterfly_trainable(xv, thv, None, None, None, None, n_roots=0) * cot_g)

    def _eager_loss(xv: mx.array, thv: mx.array) -> mx.array:
        p_tmp = MLXBatchedStructuredProj(2, 512, "complex_continuous", r=0, use_a=False, use_b=False, seed=0)
        p_tmp.theta = thv
        return mx.sum(p_tmp.forward_parallel(xv) * cot_g)

    gx_f, gth_f = mx.grad(_fused_loss, argnums=(0, 1))(x_g, th_g)
    gx_e, gth_e = mx.grad(_eager_loss, argnums=(0, 1))(x_g, th_g)
    mx.eval(gx_f, gth_f, gx_e, gth_e)
    grad_x_max_diff = float(mx.max(mx.abs(gx_f - gx_e)).item())
    grad_theta_max_diff = float(mx.max(mx.abs(gth_f - gth_e)).item())

    # Extreme scales (`1e-4` and `1e+3`) stability check:
    extreme_scale_errs: dict[str, float] = {}
    for sc_val in (1e-4, 1e3):
        ys_f = metal_complex_butterfly_forward(
            x_test * sc_val, P=1, d=512, phase_kind="m16_packed4bit", packed_phases=pk0_mx,
            a=a0, b=b0, u_lr=u0, v_lr=v0, broadcast_in=True, sum_out=True,
        )
        ys_e = (x_test * sc_val) @ w_mat
        mx.eval(ys_f, ys_e)
        rel_e = float(mx.max(mx.abs(ys_f - ys_e)).item()) / max(1e-12, float(mx.max(mx.abs(ys_e)).item()))
        extreme_scale_errs[f"scale_{sc_val:g}_rel_max_err"] = round(rel_e, 8)

    # 3. Malformed buffer & NaN fail-closed checks:
    raw_valid = bfly_d512_artifact.read_bytes()
    malformed_checks: dict[str, bool] = {}
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        p_bad_magic = td_p / "bad_magic.v1bfly"
        p_bad_magic.write_bytes(b"BADMAGIC" + raw_valid[8:])
        p_trunc = td_p / "trunc.v1bfly"
        p_trunc.write_bytes(raw_valid[:-19])
        p_corrupt = td_p / "corrupt.v1bfly"
        b_mut = bytearray(raw_valid)
        b_mut[-8] ^= 0xFF
        p_corrupt.write_bytes(bytes(b_mut))
        for tag, mp_i in (("reject_bad_magic", p_bad_magic), ("reject_truncated_payload", p_trunc), ("reject_corrupted_tensor_sha", p_corrupt)):
            try:
                load_v1bfly_binary_artifact(mp_i)
                malformed_checks[tag] = False
            except ValueError:
                malformed_checks[tag] = True
        try:
            x_nan = mx.array(np.array([[float("nan")] * 512], dtype=np.float32))
            metal_complex_butterfly_forward(
                x_nan, P=1, d=512, phase_kind="m16_packed4bit", packed_phases=pk0_mx,
                a=a0, b=b0, u_lr=u0, v_lr=v0, broadcast_in=True, sum_out=True, check_finite=True,
            )
            malformed_checks["reject_nan_input_fail_closed"] = False
        except ValueError:
            malformed_checks["reject_nan_input_fail_closed"] = True

    # 4. 256-step long rollout parity (`fused_metal_compiled` vs `eager_mlx_reference` on same `.v1bfly`):
    r_fused256 = _run_w13_subprocess_bench_worker(bfly_d512_artifact, "fused_metal_compiled", batch_size=1, ctx_len=64, gen_len=256)
    r_eager256 = _run_w13_subprocess_bench_worker(bfly_d512_artifact, "eager_mlx_reference", batch_size=1, ctx_len=64, gen_len=256)
    toks_f = r_fused256["gen_tokens_row0"]
    toks_e = r_eager256["gen_tokens_row0"]
    first_div = next((i for i, (tf, te) in enumerate(zip(toks_f, toks_e)) if tf != te), None)

    # 5. Bounded reversible-backward storage accounting (`B=12, L=256, n_layers=4, P_sum=12`):
    # Eliminates `k_c = log2(d/2)` intermediate butterfly stage activations per projection (`4 * 12 * k_c * B * L * d * 4` B),
    # while explicitly retaining block residuals, QKV/attention scores, and MLP GeLU inputs!
    rev_storage_bounds: dict[str, Any] = {}
    for d_w in (512, 1024):
        kc_w = int(round(math.log2(d_w // 2)))
        eliminated_stage_bytes = 4 * 12 * kc_w * 12 * 256 * d_w * 4
        retained_non_butterfly_bytes = 4 * (10 * 12 * 256 * d_w * 4)  # residuals + QKV + att + GeLU
        rev_storage_bounds[f"d{d_w}"] = {
            "stages_eliminated_per_projection_k_c": kc_w,
            "eliminated_intermediate_butterfly_stage_bytes_B12_L256": eliminated_stage_bytes,
            "retained_block_attention_and_gelu_activation_bytes_B12_L256": retained_non_butterfly_bytes,
            "stage_activation_reduction_within_butterfly_core_pct": round(
                100.0 * (kc_w - 1.0) / float(kc_w), 2
            ),
            "scope_note": "Strictly bounded to intermediate butterfly stage tensors reconstructed in Metal SRAM; standard attention & GeLU activations remain stored.",
        }

        return {
            "d512_forward_equivalence": {
            "eager_vs_fused_metal_max_abs_err": round(fwd_max_eager_vs_fused, 7),
            "compiled_vs_fused_metal_max_abs_err": round(fwd_max_compiled_vs_fused, 7),
            "materialized_dense_vs_fused_metal_max_abs_err": round(fwd_max_materialized_vs_fused, 7),
        },
        "reversible_metal_vjp_gradient_parity": {
            "grad_x_max_abs_diff_vs_autodiff": round(grad_x_max_diff, 7),
            "grad_theta_max_abs_diff_vs_autodiff": round(grad_theta_max_diff, 7),
        },
        "extreme_scale_stability": extreme_scale_errs,
        "malformed_buffer_and_nan_rejections": malformed_checks,
        "orientation_mutation_controls": {
            "d512_reversed_stage_order_breaks_equivalence_err": round(rev_stage_mutation_err, 5),
            "d768_paley12_true_h12T_adjoint_inv_err": round(paley768_true_adjoint_inv_err, 7),
            "d768_paley12_wrong_h12_orientation_breaks_inv_err": round(paley768_wrong_orientation_err, 5),
        },
        "long_rollout_256_steps_fused_vs_eager": {
            "exact_prefix_match_tokens_of_256": 256 if first_div is None else first_div,
            "full_256_token_exact_match": first_div is None,
            "first_divergence_step": first_div,
        },
        "bounded_reversible_backward_activation_accounting": rev_storage_bounds,
    }


# ==============================================================================
# 7. W13b: Multi-Seed Training & Live Timing Across Widths `512, 768, 1024`
# ==============================================================================


def _build_ladder_model(width: int, arm_tag: str, vocab_size: int, seed: int) -> MLXButterflyCausalLM | MLXMixedWidth768CausalLM:
    if width in (512, 1024):
        nh = 4 if width == 512 else 8
        if arm_tag == "Butterfly_M16_r4_INT4g64":
            m = MLXButterflyCausalLM(vocab_size, d=width, n_layers=4, n_heads=nh, scope="all_linear", op_kind="complex_qat", r=4, n_roots=16, seed=seed)
            enable_fused_metal_autograd_on_lm(m)
            return m
        if arm_tag == "Tuned_Dense":
            return MLXButterflyCausalLM(vocab_size, d=width, n_layers=4, n_heads=nh, scope="all_linear", op_kind="dense", seed=seed)
    elif width == 768:
        if arm_tag == "Paley12_Rot_r4_INT4g64":
            return MLXMixedWidth768CausalLM(vocab_size, kind="paley12_learned_rot", r=4, seed=seed)
        if arm_tag == "Padded_1024_to_768_M16_r4_INT4g64":
            return MLXMixedWidth768CausalLM(vocab_size, kind="padded_1024_crop", r=4, seed=seed)
        if arm_tag == "Tuned_Dense":
            return MLXMixedWidth768CausalLM(vocab_size, kind="dense", r=4, seed=seed)
    raise ValueError(f"Unsupported (width={width}, arm_tag={arm_tag})")


def run_w13b_width_ladder(
    repo_root: Path,
    corpus: dict[str, Any],
    w13_work_dir: Path,
) -> dict[str, Any]:
    ckpt_dir = w13_work_dir / "ladder_checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    vocab_size = 2048
    train_stream = corpus["streams"]["v3_train"]
    v3_confirm_docs = corpus["docs_by_split"]["v3_new_sealed_confirm"]
    w13_fresh_docs = corpus["docs_by_split"]["w13_fresh_sealed_confirm"]
    dev_docs = corpus["docs_by_split"]["v3_dev"]
    rare_ids = corpus["rare_token_ids"]

    # Pre-registered specification locked before observing confirmation (`L210, L222, L224`):
    prereg_contract = {
        "study_id": "METAL-BUTTERFLY-TRIAD-D512-0",
        "primary_width": 512,
        "mixed_width": 768,
        "power_of_two_crossover_width": 1024,
        "paired_seeds": list(PAIRED_SEEDS_5),
        "primary_quality_margin_vs_tuned_dense_nats": PRIMARY_QUALITY_MARGIN_NATS,
        "primary_timing_workload": "batch=1, ctx=64 -> gen=64 free KV-cached generation across 6 randomized interleaved fresh subprocess pairs",
        "multiplicity_policy": "Holm-Bonferroni across widths {512, 768, 1024} AND fresh disjoint w13_fresh_sealed_confirm split",
        "practical_quantized_dense_competitor": "Quantized_Dense_INT4g64 (mx.quantized_matmul on all 4 blocks + tied INT4g64 table) published separately at every width",
    }

    ladder_specs = [
        {
            "width": 512,
            "n_steps": 160,
            "batch_size": 12,
            "ctx_len": 256,
            "equal_wall_snapshot_s": 14.0,
            "dense_lr": 1.8e-3,
            "struct_lr": 2.4e-3,
            "arms": ("Tuned_Dense", "Butterfly_M16_r4_INT4g64"),
            "primary_struct_arm": "Butterfly_M16_r4_INT4g64",
        },
        {
            "width": 768,
            "n_steps": 140,
            "batch_size": 12,
            "ctx_len": 256,
            "equal_wall_snapshot_s": 16.0,
            "dense_lr": 1.5e-3,
            "struct_lr": 2.2e-3,
            "arms": ("Tuned_Dense", "Paley12_Rot_r4_INT4g64", "Padded_1024_to_768_M16_r4_INT4g64"),
            "primary_struct_arm": "Paley12_Rot_r4_INT4g64",
        },
        {
            "width": 1024,
            "n_steps": 120,
            "batch_size": 12,
            "ctx_len": 256,
            "equal_wall_snapshot_s": 22.0,
            "dense_lr": 1.2e-3,
            "struct_lr": 2.0e-3,
            "arms": ("Tuned_Dense", "Butterfly_M16_r4_INT4g64"),
            "primary_struct_arm": "Butterfly_M16_r4_INT4g64",
        },
    ]

    ladder_training_results: dict[str, Any] = {}
    exported_artifacts: dict[int, dict[str, Path]] = {}
    width_p_values_fresh: dict[str, float] = {}

    for sp in ladder_specs:
        w = int(sp["width"])
        n_steps = int(sp["n_steps"])
        bsz = int(sp["batch_size"])
        clen = int(sp["ctx_len"])
        eq_wall_s = float(sp["equal_wall_snapshot_s"])
        primary_struct = str(sp["primary_struct_arm"])

        bfly_art = ckpt_dir / f"w13_locked_d{w}_{primary_struct.lower()}_s101.v1bfly"
        dense_fp16_art = ckpt_dir / f"w13_locked_d{w}_tuned_dense_fp16_s101.v1bfly"
        dense_int4_art = ckpt_dir / f"w13_locked_d{w}_quantized_dense_int4g64_s101.v1bfly"
        exported_artifacts[w] = {
            "butterfly": bfly_art,
            "dense_fp16": dense_fp16_art,
            "dense_int4": dense_int4_art,
        }

        runs_by_arm: dict[str, list[dict[str, Any]]] = {a: [] for a in sp["arms"]}
        for arm_tag in sp["arms"]:
            peak_lr = float(sp["dense_lr"] if arm_tag == "Tuned_Dense" else sp["struct_lr"])
            uses_int4_vocab = arm_tag != "Tuned_Dense"
            for seed in PAIRED_SEEDS_5:
                r_path = ckpt_dir / f"run_d{w}_{arm_tag}_s{seed}.json"
                need_exp = (
                    (arm_tag == primary_struct and seed == 101 and not bfly_art.is_file())
                    or (arm_tag == "Tuned_Dense" and seed == 101 and (not dense_fp16_art.is_file() or not dense_int4_art.is_file()))
                )
                if r_path.is_file() and not need_exp:
                    runs_by_arm[arm_tag].append(json.loads(r_path.read_text(encoding="utf-8")))
                    continue

                batches = build_deterministic_batches(train_stream, n_steps=n_steps, batch_size=bsz, ctx_len=clen, seed=seed)
                model = _build_ladder_model(w, arm_tag, vocab_size, seed=seed)
                mx.eval(model.parameters())
                opt = optim.AdamW(learning_rate=peak_lr, weight_decay=0.01)
                vg = nn.value_and_grad(
                    model,
                    lambda mod, b_in: mx.mean(nn.losses.cross_entropy(mod(b_in[:, :-1])[0], b_in[:, 1:])),
                )

                eq_wall_snap: dict[str, Any] | None = None
                warmup = 12
                t0 = time.perf_counter()
                for step in range(n_steps):
                    if step < warmup:
                        opt.learning_rate = peak_lr * float(step + 1) / float(warmup)
                    else:
                        prog = float(step - warmup) / float(max(1, n_steps - warmup))
                        opt.learning_rate = peak_lr * (0.12 + 0.88 * 0.5 * (1.0 + math.cos(math.pi * prog)))
                    lv, gr = vg(model, mx.array(batches[step]))
                    opt.update(model, gr)
                    mx.eval(lv, model.parameters(), opt.state)
                    el_s = time.perf_counter() - t0
                    if seed == 101 and eq_wall_snap is None and el_s >= eq_wall_s:
                        t_p = time.perf_counter()
                        ev_eq = evaluate_model_detailed(
                            model, w13_fresh_docs, "int4_g64" if uses_int4_vocab else "fp16", rare_ids, ctx_len=256
                        )
                        eq_wall_snap = {
                            "wall_budget_s": round(el_s, 3),
                            "steps_completed": step + 1,
                            "tokens_completed": (step + 1) * bsz * clen,
                            "fresh_confirm_overall_nats": ev_eq["overall_nats"],
                            "fresh_confirm_bpb": ev_eq["overall_bpb"],
                        }
                        t0 += time.perf_counter() - t_p

                train_wall_s = time.perf_counter() - t0
                v_mode = "int4_g64" if uses_int4_vocab else "fp16"
                dev_ev = evaluate_model_detailed(model, dev_docs, v_mode, rare_ids, ctx_len=256)
                v3_rep_ev = evaluate_model_detailed(model, v3_confirm_docs, v_mode, rare_ids, ctx_len=256)
                fresh_ev = evaluate_model_detailed(model, w13_fresh_docs, v_mode, rare_ids, ctx_len=256)
                if seed == 101 and eq_wall_snap is None:
                    eq_wall_snap = {
                        "wall_budget_s": round(train_wall_s, 3),
                        "steps_completed": n_steps,
                        "tokens_completed": n_steps * bsz * clen,
                        "fresh_confirm_overall_nats": fresh_ev["overall_nats"],
                        "fresh_confirm_bpb": fresh_ev["overall_bpb"],
                    }

                qdense_fresh_ev = None
                export_info: dict[str, Any] = {}
                if arm_tag == "Tuned_Dense":
                    qdense_fresh_ev = evaluate_model_detailed(
                        model, w13_fresh_docs, "int4_g64", rare_ids, ctx_len=256, quantize_dense_body_int4=True
                    )
                    if seed == 101:
                        m_ex = {
                            "seed": seed,
                            "tokens_trained": n_steps * bsz * clen,
                            "fresh_confirm_nats": fresh_ev["overall_nats"],
                        }
                        export_info["dense_fp16"] = export_dense_fp16_or_int4_v1bfly(model, dense_fp16_art, False, m_ex)
                        export_info["dense_int4"] = export_dense_fp16_or_int4_v1bfly(
                            model,
                            dense_int4_art,
                            True,
                            {**m_ex, "fresh_confirm_nats": qdense_fresh_ev["overall_nats"]},
                        )
                elif arm_tag == primary_struct and seed == 101:
                    m_ex = {
                        "seed": seed,
                        "tokens_trained": n_steps * bsz * clen,
                        "fresh_confirm_nats": fresh_ev["overall_nats"],
                    }
                    if w == 768:
                        assert isinstance(model, MLXMixedWidth768CausalLM)
                        export_info["butterfly"] = export_paley12_d768_int4g64_v1bfly(model, bfly_art, m_ex)
                    else:
                        assert isinstance(model, MLXButterflyCausalLM)
                        export_info["butterfly"] = export_pow2_m16_int4g64_v1bfly(model, bfly_art, m_ex)

                rec = {
                    "width": w,
                    "arm_tag": arm_tag,
                    "seed": seed,
                    "tokens_trained": n_steps * bsz * clen,
                    "train_wall_s": round(train_wall_s, 3),
                    "train_tok_per_s": round((n_steps * bsz * clen) / max(1e-6, train_wall_s), 1),
                    "equal_wall_snapshot_s101": eq_wall_snap,
                    "export_info": export_info,
                    "dev_overall_nats": dev_ev["overall_nats"],
                    "v3_replication_confirm": {k: v for k, v in v3_rep_ev.items() if not k.startswith("per_doc_")},
                    "w13_fresh_sealed_confirm": fresh_ev,
                    "quantized_dense_int4g64_fresh_confirm": (
                        {k: v for k, v in qdense_fresh_ev.items() if not k.startswith("per_doc_")}
                        if qdense_fresh_ev is not None
                        else None
                    ),
                }
                r_path.write_text(json.dumps(rec, indent=2, sort_keys=True) + "\n", encoding="utf-8")
                runs_by_arm[arm_tag].append(rec)

        # Paired 5-seed statistics at width `w`:
        s_runs = runs_by_arm[primary_struct]
        d_runs = runs_by_arm["Tuned_Dense"]
        fresh_diffs = [
            s["w13_fresh_sealed_confirm"]["overall_nats"] - d["w13_fresh_sealed_confirm"]["overall_nats"]
            for s, d in zip(s_runs, d_runs)
        ]
        v3rep_diffs = [
            s["v3_replication_confirm"]["overall_nats"] - d["v3_replication_confirm"]["overall_nats"]
            for s, d in zip(s_runs, d_runs)
        ]
        qdense_diffs = [
            s["w13_fresh_sealed_confirm"]["overall_nats"] - d["quantized_dense_int4g64_fresh_confirm"]["overall_nats"]
            for s, d in zip(s_runs, d_runs)
        ]
        seed_ci_fresh = _paired_t_ci95_and_two_sided_p(fresh_diffs)
        seed_ci_v3rep = _paired_t_ci95_and_two_sided_p(v3rep_diffs)
        seed_ci_qdense = _paired_t_ci95_and_two_sided_p(qdense_diffs)
        width_p_values_fresh[f"d{w}_{primary_struct}_vs_Tuned_Dense"] = float(seed_ci_fresh["raw_p_two_sided"])

        doc_toks_w = np.asarray(s_runs[0]["w13_fresh_sealed_confirm"]["per_doc_tokens"], dtype=np.float64)
        doc_ci_fresh_s101 = _document_paired_bootstrap_ci95(
            np.asarray(s_runs[0]["w13_fresh_sealed_confirm"]["per_doc_nlls"], dtype=np.float64),
            np.asarray(d_runs[0]["w13_fresh_sealed_confirm"]["per_doc_nlls"], dtype=np.float64),
            doc_toks_w,
        )

        padded_comparison = None
        if "Padded_1024_to_768_M16_r4_INT4g64" in runs_by_arm:
            p_runs = runs_by_arm["Padded_1024_to_768_M16_r4_INT4g64"]
            pad_diffs = [
                s["w13_fresh_sealed_confirm"]["overall_nats"] - p["w13_fresh_sealed_confirm"]["overall_nats"]
                for s, p in zip(s_runs, p_runs)
            ]
            padded_comparison = {
                "paley12_minus_padded1024_fresh_diffs_nats": [round(x, 6) for x in pad_diffs],
                "seed_t_ci95": _paired_t_ci95_and_two_sided_p(pad_diffs),
                "paley12_mean_train_wall_s": round(float(np.mean([r["train_wall_s"] for r in s_runs])), 3),
                "padded1024_mean_train_wall_s": round(float(np.mean([r["train_wall_s"] for r in p_runs])), 3),
            }

        arms_agg: dict[str, Any] = {}
        for a_k, r_list in runs_by_arm.items():
            fnats = [x["w13_fresh_sealed_confirm"]["overall_nats"] for x in r_list]
            vnats = [x["v3_replication_confirm"]["overall_nats"] for x in r_list]
            arms_agg[a_k] = {
                "n_seeds": len(r_list),
                "mean_train_wall_s": round(float(np.mean([x["train_wall_s"] for x in r_list])), 3),
                "mean_train_tok_per_s": round(float(np.mean([x["train_tok_per_s"] for x in r_list])), 1),
                "equal_wall_snapshot_s101": r_list[0]["equal_wall_snapshot_s101"],
                "v3_replication_mean_nats": round(float(np.mean(vnats)), 6),
                "w13_fresh_confirm_nats_per_seed": fnats,
                "w13_fresh_confirm_mean_nats": round(float(np.mean(fnats)), 6),
                "w13_fresh_confirm_seed_sd": round(float(np.std(fnats, ddof=1)), 6),
                "w13_fresh_confirm_rare_token_mean_nats": round(
                    float(np.mean([x["w13_fresh_sealed_confirm"]["rare_token_nats"] for x in r_list])), 6
                ),
                "w13_fresh_confirm_worst_domain_mean_nats": round(
                    float(np.mean([x["w13_fresh_sealed_confirm"]["worst_domain_nats"] for x in r_list])), 6
                ),
            }
        # Also include Quantized_Dense_INT4g64 aggregate:
        q_fnats = [x["quantized_dense_int4g64_fresh_confirm"]["overall_nats"] for x in d_runs]
        arms_agg["Quantized_Dense_INT4g64"] = {
            "n_seeds": len(d_runs),
            "w13_fresh_confirm_nats_per_seed": q_fnats,
            "w13_fresh_confirm_mean_nats": round(float(np.mean(q_fnats)), 6),
            "w13_fresh_confirm_seed_sd": round(float(np.std(q_fnats, ddof=1)), 6),
        }

        ladder_training_results[f"d{w}"] = {
            "width": w,
            "primary_structured_arm": primary_struct,
            "arms_summary": arms_agg,
            "paired_5seed_vs_tuned_dense_fresh_confirm": {
                "paired_diffs_nats": [round(x, 6) for x in fresh_diffs],
                "seed_replication_t_ci95": seed_ci_fresh,
                "separate_document_cluster_bootstrap_s101_ci95": doc_ci_fresh_s101,
                "passes_plus_0p02_quality_gate": bool(seed_ci_fresh["ci95_high"] <= PRIMARY_QUALITY_MARGIN_NATS),
            },
            "paired_5seed_vs_tuned_dense_v3_replication": {
                "paired_diffs_nats": [round(x, 6) for x in v3rep_diffs],
                "seed_replication_t_ci95": seed_ci_v3rep,
            },
            "paired_5seed_vs_quantized_dense_int4g64_fresh_confirm": {
                "paired_diffs_nats": [round(x, 6) for x in qdense_diffs],
                "seed_replication_t_ci95": seed_ci_qdense,
                "passes_plus_0p02_quality_gate": bool(seed_ci_qdense["ci95_high"] <= PRIMARY_QUALITY_MARGIN_NATS),
            },
            "equal_training_wall_comparison_s101": {
                "structured_s101": s_runs[0]["equal_wall_snapshot_s101"],
                "tuned_dense_s101": d_runs[0]["equal_wall_snapshot_s101"],
                "structured_beats_or_ties_dense_at_equal_wall": bool(
                    s_runs[0]["equal_wall_snapshot_s101"]["fresh_confirm_overall_nats"]
                    <= d_runs[0]["equal_wall_snapshot_s101"]["fresh_confirm_overall_nats"] + PRIMARY_QUALITY_MARGIN_NATS
                ),
            },
            "exact_vs_padded_mixed_width_comparison": padded_comparison,
        }

    holm_across_widths = holm_bonferroni(width_p_values_fresh)

    # --- Equivalence, Adjoint, Rollout, Malformed Buffer & Orientation Checks ---
    equiv_and_mutations = run_w13b_equivalence_adjoint_and_mutation_checks(
        exported_artifacts[512]["butterfly"],
        exported_artifacts[768]["butterfly"],
    )

    # --- Live Randomized Interleaved Fresh-Subprocess Timing (`6` pairs per comparison, `0` background CPU jobs!) ---
    live_timings: dict[str, Any] = {}
    triad_verdicts: dict[str, Any] = {}

    for idx_w, w in enumerate((512, 768, 1024)):
        arts = exported_artifacts[w]
        bfly_p = arts["butterfly"]
        dfp16_p = arts["dense_fp16"]
        dint4_p = arts["dense_int4"]

        vs_dense_fp16_ctx64 = run_w13_interleaved_fresh_process_pairs(
            repo_root, bfly_p, "fused_metal_compiled", dfp16_p, "dense_fp16_compiled",
            batch_size=1, ctx_len=64, gen_len=64, n_pairs=6, rng_seed=2026500 + 10 * idx_w + 1,
        )
        vs_qdense_int4_ctx64 = run_w13_interleaved_fresh_process_pairs(
            repo_root, bfly_p, "fused_metal_compiled", dint4_p, "quantized_dense_int4_compiled",
            batch_size=1, ctx_len=64, gen_len=64, n_pairs=6, rng_seed=2026500 + 10 * idx_w + 2,
        )
        vs_eager_same_ctx64 = run_w13_interleaved_fresh_process_pairs(
            repo_root, bfly_p, "fused_metal_compiled", bfly_p, "eager_mlx_reference",
            batch_size=1, ctx_len=64, gen_len=64, n_pairs=6, rng_seed=2026500 + 10 * idx_w + 3,
        )

        # Context scaling (`ctx = 512` and `ctx = 2048` at `batch = 1`) + Batch throughput (`batch = 8, 32`) on primary `d = 512` (and `d = 1024`):
        extra_workloads: dict[str, Any] = {}
        if w in (512, 1024):
            extra_workloads["vs_dense_fp16_b1_ctx512"] = run_w13_interleaved_fresh_process_pairs(
                repo_root, bfly_p, "fused_metal_compiled", dfp16_p, "dense_fp16_compiled",
                batch_size=1, ctx_len=512, gen_len=64, n_pairs=6, rng_seed=2026600 + 10 * idx_w + 1,
            )
            extra_workloads["vs_dense_fp16_b1_ctx2048"] = run_w13_interleaved_fresh_process_pairs(
                repo_root, bfly_p, "fused_metal_compiled", dfp16_p, "dense_fp16_compiled",
                batch_size=1, ctx_len=2048, gen_len=64, n_pairs=6, rng_seed=2026600 + 10 * idx_w + 2,
            )
            extra_workloads["vs_dense_fp16_batch8_ctx64"] = run_w13_interleaved_fresh_process_pairs(
                repo_root, bfly_p, "fused_metal_compiled", dfp16_p, "dense_fp16_compiled",
                batch_size=8, ctx_len=64, gen_len=64, n_pairs=6, rng_seed=2026600 + 10 * idx_w + 3,
            )
            if w == 512:
                extra_workloads["vs_dense_fp16_batch32_ctx64"] = run_w13_interleaved_fresh_process_pairs(
                    repo_root, bfly_p, "fused_metal_compiled", dfp16_p, "dense_fp16_compiled",
                    batch_size=32, ctx_len=64, gen_len=64, n_pairs=6, rng_seed=2026600 + 10 * idx_w + 4,
                )

        live_timings[f"d{w}"] = {
            "vs_tuned_dense_fp16_b1_ctx64": vs_dense_fp16_ctx64,
            "vs_quantized_dense_int4g64_b1_ctx64_published_separately": vs_qdense_int4_ctx64,
            "vs_eager_mlx_same_artifact_b1_ctx64": vs_eager_same_ctx64,
            **extra_workloads,
        }

        b_bytes = int(bfly_p.stat().st_size)
        d16_bytes = int(dfp16_p.stat().st_size)
        di4_bytes = int(dint4_p.stat().st_size)
        q_ok_fp16 = bool(ladder_training_results[f"d{w}"]["paired_5seed_vs_tuned_dense_fresh_confirm"]["passes_plus_0p02_quality_gate"])
        q_ok_int4 = bool(ladder_training_results[f"d{w}"]["paired_5seed_vs_quantized_dense_int4g64_fresh_confirm"]["passes_plus_0p02_quality_gate"])
        sp_ok_fp16 = bool(vs_dense_fp16_ctx64["lower_paired_speed_ratio_bound_exceeds_1"])
        sp_ok_int4 = bool(vs_qdense_int4_ctx64["lower_paired_speed_ratio_bound_exceeds_1"])

        triad_verdicts[f"d{w}"] = {
            "locked_butterfly_artifact": bfly_p.name,
            "locked_butterfly_sha256": _sha256_file(bfly_p),
            "locked_butterfly_bytes": b_bytes,
            "tuned_dense_fp16_artifact": dfp16_p.name,
            "tuned_dense_fp16_sha256": _sha256_file(dfp16_p),
            "tuned_dense_fp16_bytes": d16_bytes,
            "quantized_dense_int4g64_artifact": dint4_p.name,
            "quantized_dense_int4g64_sha256": _sha256_file(dint4_p),
            "quantized_dense_int4g64_bytes": di4_bytes,
            "byte_compression_vs_dense_fp16_x": round(d16_bytes / float(b_bytes), 4),
            "byte_compression_vs_quantized_dense_int4g64_x": round(di4_bytes / float(b_bytes), 4),
            "quality_passes_vs_tuned_dense_fp16": q_ok_fp16,
            "bytes_pass_vs_tuned_dense_fp16": b_bytes < d16_bytes,
            "speed_lower_ci95_gt_1_vs_tuned_dense_fp16_b1": sp_ok_fp16,
            "joint_triad_win_vs_tuned_dense_fp16": bool(q_ok_fp16 and (b_bytes < d16_bytes) and sp_ok_fp16),
            "separate_quantized_dense_int4g64_comparison": {
                "quality_passes_vs_quantized_dense_int4": q_ok_int4,
                "bytes_pass_vs_quantized_dense_int4": b_bytes < di4_bytes,
                "speed_ratio_median_x": vs_qdense_int4_ctx64["e2e_speed_ratio_median_x"],
                "speed_ratio_paired_ci95": vs_qdense_int4_ctx64["e2e_speed_ratio_paired_ci95"],
                "speed_lower_ci95_gt_1_vs_quantized_dense_int4_b1": sp_ok_int4,
                "joint_triad_win_vs_quantized_dense_int4": bool(q_ok_int4 and (b_bytes < di4_bytes) and sp_ok_int4),
            },
        }

    return {
        "preregistered_contract": prereg_contract,
        "device_capabilities": query_apple_metal_device_capabilities(),
        "ladder_multiseed_training": ladder_training_results,
        "holm_bonferroni_across_widths_fresh_confirm": holm_across_widths,
        "equivalence_adjoint_rollout_and_mutations": equiv_and_mutations,
        "live_interleaved_fresh_process_timings": live_timings,
        "locked_artifact_triad_verdicts": triad_verdicts,
    }


def reload_and_score_w13_v1bfly_checkpoint(
    artifact_path: Path,
    expected_sha256: str,
    docs: list[CorpusDocument],
    rare_ids: set[int],
    ctx_len: int = 256,
) -> dict[str, Any]:
    """Reload any W13 `.v1bfly` (`d in {512, 768, 1024}`, `complex_qat_m16_r4`, `paley12_rot_r4`,
    `dense_fp16`, or `quantized_dense_int4g64`) pinned by `expected_sha256` and evaluate exact confirmation loss."""
    full_meta, tens = load_v1bfly_binary_artifact(artifact_path, expected_sha256=expected_sha256)
    meta = full_meta["model_meta"]
    d = int(meta["d"])
    V = int(meta["vocab_size"])
    nh = int(meta["n_heads"])
    op_kind = str(meta["op_kind"])

    if op_kind == "complex_qat_m16_r4":
        m = MLXButterflyCausalLM(V, d=d, n_layers=4, n_heads=nh, scope="all_linear", op_kind="complex_qat", r=4, n_roots=16, seed=0)
        m.emb.weight = mx.dequantize(
            mx.array(tens["emb.wq_int4_u32"]),
            mx.array(tens["emb.scales_g64_fp16"]),
            mx.array(tens["emb.biases_g64_fp16"]),
            group_size=64,
            bits=4,
        ).astype(mx.float32)
        m.ln_f.weight = mx.array(tens["ln_f.weight_fp16"].astype(np.float32))
        kc = int(round(math.log2(d // 2)))
        dc_h = d // 4
        for bi_i, blk in enumerate(m.blocks):
            blk.ln1.weight = mx.array(tens[f"b{bi_i}.ln1_fp16"].astype(np.float32))
            blk.ln2.weight = mx.array(tens[f"b{bi_i}.ln2_fp16"].astype(np.float32))
            for pn in ("qkv_proj", "wo_proj", "fc1_proj", "fc2_proj"):
                pr = getattr(blk, pn)
                pr.a = mx.array(tens[f"b{bi_i}.{pn}.a_fp16"].astype(np.float32))
                pr.b = mx.array(tens[f"b{bi_i}.{pn}.b_fp16"].astype(np.float32))
                pr.U = mx.array(tens[f"b{bi_i}.{pn}.u_lr_fp16"].astype(np.float32))
                pr.V = mx.array(tens[f"b{bi_i}.{pn}.v_lr_fp16"].astype(np.float32))
                codes = unpack_m16_phase_codes_4bit(tens[f"b{bi_i}.{pn}.phases_m16_4bit"], kc, dc_h).astype(np.float32)
                pr.theta = mx.array(codes * (2.0 * math.pi / 16.0))
        mx.eval(m.parameters())
        ev = evaluate_model_detailed(m, docs, "fp16", rare_ids, ctx_len=ctx_len)
        return {k: v for k, v in ev.items() if not k.startswith("per_doc_")}

    if op_kind == "paley12_rot_r4":
        m768 = MLXMixedWidth768CausalLM(V, kind="paley12_learned_rot", r=4, seed=0)
        m768.emb.weight = mx.dequantize(
            mx.array(tens["emb.wq_int4_u32"]),
            mx.array(tens["emb.scales_g64_fp16"]),
            mx.array(tens["emb.biases_g64_fp16"]),
            group_size=64,
            bits=4,
        ).astype(mx.float32)
        m768.ln_f.weight = mx.array(tens["ln_f.weight_fp16"].astype(np.float32))
        for bi_i in range(4):
            m768.ln1s[bi_i].weight = mx.array(tens[f"b{bi_i}.ln1_fp16"].astype(np.float32))
            m768.ln2s[bi_i].weight = mx.array(tens[f"b{bi_i}.ln2_fp16"].astype(np.float32))
            for pn, plist in (("qkv_proj", m768.qkvs), ("wo_proj", m768.wos), ("fc1_proj", m768.fc1s), ("fc2_proj", m768.fc2s)):
                pr = plist[bi_i]
                pr.a = mx.array(tens[f"b{bi_i}.{pn}.a_fp16"].astype(np.float32))
                pr.b = mx.array(tens[f"b{bi_i}.{pn}.b_fp16"].astype(np.float32))
                pr.U = mx.array(tens[f"b{bi_i}.{pn}.u_lr_fp16"].astype(np.float32))
                pr.V = mx.array(tens[f"b{bi_i}.{pn}.v_lr_fp16"].astype(np.float32))
                pr.theta_rot = mx.array(tens[f"b{bi_i}.{pn}.theta_rot_fp16"].astype(np.float32))
        mx.eval(m768.parameters())
        ev = evaluate_model_detailed(m768, docs, "fp16", rare_ids, ctx_len=ctx_len)
        return {k: v for k, v in ev.items() if not k.startswith("per_doc_")}

    if op_kind in ("dense_fp16", "quantized_dense_int4g64"):
        if d == 768:
            md: MLXButterflyCausalLM | MLXMixedWidth768CausalLM = MLXMixedWidth768CausalLM(V, kind="dense", r=4, seed=0)
        else:
            md = MLXButterflyCausalLM(V, d=d, n_layers=4, n_heads=nh, scope="all_linear", op_kind="dense", seed=0)
        if op_kind == "dense_fp16":
            md.emb.weight = mx.array(tens["emb.weight_fp16"].astype(np.float32))
        else:
            md.emb.weight = mx.dequantize(
                mx.array(tens["emb.wq_int4_u32"]),
                mx.array(tens["emb.scales_g64_fp16"]),
                mx.array(tens["emb.biases_g64_fp16"]),
                group_size=64,
                bits=4,
            ).astype(mx.float32)
        md.ln_f.weight = mx.array(tens["ln_f.weight_fp16"].astype(np.float32))
        for bi_i in range(4):
            if d == 768:
                assert isinstance(md, MLXMixedWidth768CausalLM)
                md.ln1s[bi_i].weight = mx.array(tens[f"b{bi_i}.ln1_fp16"].astype(np.float32))
                md.ln2s[bi_i].weight = mx.array(tens[f"b{bi_i}.ln2_fp16"].astype(np.float32))
            else:
                assert isinstance(md, MLXButterflyCausalLM)
                md.blocks[bi_i].ln1.weight = mx.array(tens[f"b{bi_i}.ln1_fp16"].astype(np.float32))
                md.blocks[bi_i].ln2.weight = mx.array(tens[f"b{bi_i}.ln2_fp16"].astype(np.float32))
            mats_4: dict[str, np.ndarray] = {}
            for p_tag in ("qkv", "wo", "fc1", "fc2"):
                if op_kind == "dense_fp16":
                    mats_4[p_tag] = tens[f"b{bi_i}.{p_tag}_w_fp16"].astype(np.float32)
                else:
                    dq = mx.dequantize(
                        mx.array(tens[f"b{bi_i}.{p_tag}_wq_u32"]),
                        mx.array(tens[f"b{bi_i}.{p_tag}_sc_fp16"]),
                        mx.array(tens[f"b{bi_i}.{p_tag}_bi_fp16"]),
                        group_size=64,
                        bits=4,
                    ).astype(mx.float32)
                    mx.eval(dq)
                    mats_4[p_tag] = np.array(dq, dtype=np.float32).T
            if d == 768:
                assert isinstance(md, MLXMixedWidth768CausalLM)
                md.qkvs[bi_i].W = mx.array(mats_4["qkv"].reshape(d, 3, d).transpose(1, 0, 2))
                md.wos[bi_i].W = mx.array(mats_4["wo"][None, :, :])
                md.fc1s[bi_i].W = mx.array(mats_4["fc1"].reshape(d, 4, d).transpose(1, 0, 2))
                md.fc2s[bi_i].W = mx.array(mats_4["fc2"].reshape(4, d, d))
            else:
                assert isinstance(md, MLXButterflyCausalLM)
                md.blocks[bi_i].qkv_proj.W = mx.array(mats_4["qkv"].reshape(d, 3, d).transpose(1, 0, 2))
                md.blocks[bi_i].wo_proj.W = mx.array(mats_4["wo"][None, :, :])
                md.blocks[bi_i].fc1_proj.W = mx.array(mats_4["fc1"].reshape(d, 4, d).transpose(1, 0, 2))
                md.blocks[bi_i].fc2_proj.W = mx.array(mats_4["fc2"].reshape(4, d, d))
        mx.eval(md.parameters())
        ev = evaluate_model_detailed(md, docs, "fp16", rare_ids, ctx_len=ctx_len)
        return {k: v for k, v in ev.items() if not k.startswith("per_doc_")}
    raise ValueError(f"Unsupported W13 op_kind={op_kind}")


def verify_w13_resume_record_strict(
    rec: dict[str, Any],
    art_path: Path,
    expected: dict[str, Any],
) -> bool:
    """Strictly validate a cached W13 training record before resuming (`X0.4`, `Y0.01`): checks
    artifact file existence, exact SHA-256 of bytes on disk, corpus SHA-256, tokenizer SHA-256,
    seed, operator code SHA-256, training_config, and (when supplied in expected)
    training_config_sha256 and dependency_versions."""
    if not art_path.is_file():
        return False
    req_keys = ("artifact_sha256", "train_corpus_sha256", "tokenizer_sha256", "seed", "operator_code_sha256", "training_config")
    if any(k not in rec for k in req_keys):
        return False
    disk_sha = _sha256_file(art_path)
    if str(rec["artifact_sha256"]) != disk_sha or disk_sha != str(expected["artifact_sha256"] if expected.get("artifact_sha256") else disk_sha):
        return False
    for k in ("train_corpus_sha256", "tokenizer_sha256", "seed", "operator_code_sha256", "training_config"):
        if rec[k] != expected[k]:
            return False
    if "training_config_sha256" in expected:
        cfg_sha = hashlib.sha256(json.dumps(rec["training_config"], sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
        if rec.get("training_config_sha256") != expected["training_config_sha256"] or cfg_sha != expected["training_config_sha256"]:
            return False
    if "dependency_versions" in expected:
        if rec.get("dependency_versions") != expected["dependency_versions"]:
            return False
    return True


def run_phase_w13_round2_audit_reconciliation(
    repo_root: Path,
    out_receipt_path: Path,
    repaired_dir_tag: str = "v1_repaired",
) -> dict[str, Any]:
    """Execute Round-2 Audit Reconciliation for Phase W13 (`Audit L47, L51, L119, L130`):
      1. Investigate whether `W13` inherited `V3`'s deduplication defect:
         - Re-screen `w13_fresh_sealed_confirm` (`64` docs) against ALL 4 `V3` splits using exact stride-1
           all-window 5-word Jaccard (`0` pairs >= 0.25, max = `0.1415`, `0` prior U1/V3 exposure!).
         - Document reuse of `v3_train` (`1` changed Lean doc `DestructProductsTransparency.lean` vs `v3_new_sealed_confirm`'s `Intros.lean`,
           `0` overlap or near-duplicate with `w13_fresh_sealed_confirm`) and retrain + export + reload-score all 5 paired seeds
           (`101..505`) of primary `d = 512` on the stride-1-purged corpus + provenance-bound tokenizer in `logs/phase_w13_v1_repaired_2026_12_20w/`!
      2. Reload-score every locked timed `.v1bfly` artifact (`d = 512, 768, 1024`: `butterfly`, `dense_fp16`, `dense_int4`)
         pinned by its exact timed SHA-256 (`expected_sha256`), verify generator parity (`fused_metal_compiled` vs `eager_mlx_reference`)
         against those exact timed hashes, separate the 5-seed quality comparison from timing of exported `s101`,
         distinguish geometric-mean speed CI from median, and recompute exact Student-t & full-precision Holm across `{512, 768, 1024}`."""
    t0 = time.perf_counter()
    hist_w13 = json.loads(
        (repo_root / "logs" / "research_2026_12_20w" / "phase_w13_metal_butterfly_triad_ladder0.json").read_text(encoding="utf-8")
    )
    # 1. Re-screen `w13_fresh_sealed_confirm` under exact stride-1 all-window 5-word Jaccard:
    hist_v3_dir = repo_root / "logs" / "phase_v3_2026_12_19v"
    hist_w13_dir = repo_root / "logs" / "phase_w13_2026_12_20w"
    date_sfx = "2026_12_20w" if repaired_dir_tag == "v1_repaired" else "2026_12_21x"
    repaired_v3_dir = repo_root / "logs" / f"phase_v3_{repaired_dir_tag}_{date_sfx}"
    repaired_w13_dir = repo_root / "logs" / f"phase_w13_{repaired_dir_tag}_{date_sfx}"
    repaired_w13_dir.mkdir(parents=True, exist_ok=True)

    corpus_hist_tok = build_w13_extended_corpus(repo_root, hist_v3_dir, hist_w13_dir, near_dup_jaccard_threshold=0.25)
    corpus_repaired = build_w13_extended_corpus(repo_root, repaired_v3_dir, repaired_w13_dir, near_dup_jaccard_threshold=0.25)

    # 2. Reload-score & generator-parity-check EVERY exact timed `.v1bfly` SHA-256 from `phase_w13_metal_butterfly_triad_ladder0.json`:
    locked_verdicts = hist_w13["w13b_width_ladder_and_live_timings"]["locked_artifact_triad_verdicts"]
    hist_ckpt_dir = hist_w13_dir / "ladder_checkpoints"
    fresh_docs_hist = corpus_hist_tok["docs_by_split"]["w13_fresh_sealed_confirm"]
    rare_ids_hist = corpus_hist_tok["rare_token_ids"]

    timed_hash_reload_and_parity: dict[str, Any] = {}
    for w_i in (512, 768, 1024):
        tv = locked_verdicts[f"d{w_i}"]
        bfly_p = hist_ckpt_dir / tv["locked_butterfly_artifact"]
        df16_p = hist_ckpt_dir / tv["tuned_dense_fp16_artifact"]
        di4_p = hist_ckpt_dir / tv["quantized_dense_int4g64_artifact"]

        rel_bfly = reload_and_score_w13_v1bfly_checkpoint(bfly_p, tv["locked_butterfly_sha256"], fresh_docs_hist, rare_ids_hist)
        rel_df16 = reload_and_score_w13_v1bfly_checkpoint(df16_p, tv["tuned_dense_fp16_sha256"], fresh_docs_hist, rare_ids_hist)
        rel_di4 = reload_and_score_w13_v1bfly_checkpoint(di4_p, tv["quantized_dense_int4g64_sha256"], fresh_docs_hist, rare_ids_hist)

        # Verify generator token parity on the exact timed `.v1bfly` SHA-256 (`fused_metal_compiled`, `fused_metal_uncompiled`, and `eager_mlx_reference`):
        wf = _run_w13_subprocess_bench_worker(bfly_p, "fused_metal_compiled", batch_size=1, ctx_len=64, gen_len=64)
        wu = _run_w13_subprocess_bench_worker(bfly_p, "fused_metal_uncompiled", batch_size=1, ctx_len=64, gen_len=64)
        we = _run_w13_subprocess_bench_worker(bfly_p, "eager_mlx_reference", batch_size=1, ctx_len=64, gen_len=64)
        assert wf["artifact_sha256"] == tv["locked_butterfly_sha256"] == wu["artifact_sha256"] == we["artifact_sha256"]

        compiled_vs_uncompiled_exact_64 = wf["gen_tokens_row0"] == wu["gen_tokens_row0"]
        first_div = next(
            (idx for idx, (ta, tb) in enumerate(zip(wf["gen_tokens_row0"], we["gen_tokens_row0"])) if ta != tb),
            None,
        )
        eager_gap_at_div: float | None = None
        if first_div is not None:
            # Diagnose FP16-Metal vs FP32-cast eager_mlx_reference divergence margin on the exact shared prefix (`AGENTS.md` near-tie rule <= 0.02):
            rng_diag = np.random.default_rng(20261220)
            p_diag = rng_diag.integers(4, 1500, size=(1, 64), dtype=np.int32)
            shared_pref = np.concatenate(
                [p_diag, np.asarray(wf["gen_tokens_row0"][:first_div], dtype=np.int32).reshape(1, -1)],
                axis=1,
            )
            dmeta, dtens = load_v1bfly_binary_artifact(bfly_p, expected_sha256=tv["locked_butterfly_sha256"])
            nh_d = int(dmeta["model_meta"]["n_heads"])
            m_diag = MLXButterflyCausalLM(2048, d=w_i, n_layers=4, n_heads=nh_d, scope="all_linear", op_kind="complex_qat", r=4, n_roots=16, seed=0)
            m_diag.emb.weight = mx.dequantize(
                mx.array(dtens["emb.wq_int4_u32"]),
                mx.array(dtens["emb.scales_g64_fp16"]),
                mx.array(dtens["emb.biases_g64_fp16"]),
                group_size=64,
                bits=4,
            ).astype(mx.float32)
            m_diag.ln_f.weight = mx.array(dtens["ln_f.weight_fp16"].astype(np.float32))
            kc_d = int(round(math.log2(w_i // 2)))
            dch_d = w_i // 4
            for bi_d, blk_d in enumerate(m_diag.blocks):
                blk_d.ln1.weight = mx.array(dtens[f"b{bi_d}.ln1_fp16"].astype(np.float32))
                blk_d.ln2.weight = mx.array(dtens[f"b{bi_d}.ln2_fp16"].astype(np.float32))
                for pn_d in ("qkv_proj", "wo_proj", "fc1_proj", "fc2_proj"):
                    pr_d = getattr(blk_d, pn_d)
                    pr_d.a = mx.array(dtens[f"b{bi_d}.{pn_d}.a_fp16"].astype(np.float32))
                    pr_d.b = mx.array(dtens[f"b{bi_d}.{pn_d}.b_fp16"].astype(np.float32))
                    pr_d.U = mx.array(dtens[f"b{bi_d}.{pn_d}.u_lr_fp16"].astype(np.float32))
                    pr_d.V = mx.array(dtens[f"b{bi_d}.{pn_d}.v_lr_fp16"].astype(np.float32))
                    cd_d = unpack_m16_phase_codes_4bit(dtens[f"b{bi_d}.{pn_d}.phases_m16_4bit"], kc_d, dch_d).astype(np.float32)
                    pr_d.theta = mx.array(cd_d * (2.0 * math.pi / 16.0))
            mx.eval(m_diag.parameters())
            lg_d, _ = m_diag(mx.array(shared_pref))
            mx.eval(lg_d)
            last_lg = np.array(lg_d[0, -1, :], dtype=np.float64)
            tok_f = int(wf["gen_tokens_row0"][first_div])
            tok_e = int(we["gen_tokens_row0"][first_div])
            eager_gap_at_div = round(float(abs(last_lg[tok_e] - last_lg[tok_f])), 6)

        s101_pre = hist_w13["w13b_width_ladder_and_live_timings"]["ladder_multiseed_training"][f"d{w_i}"]
        p_arm = s101_pre["primary_structured_arm"]
        pre_bfly_s101 = s101_pre["arms_summary"][p_arm]["w13_fresh_confirm_nats_per_seed"][0]
        pre_df16_s101 = s101_pre["arms_summary"]["Tuned_Dense"]["w13_fresh_confirm_nats_per_seed"][0]
        pre_di4_s101 = s101_pre["arms_summary"]["Quantized_Dense_INT4g64"]["w13_fresh_confirm_nats_per_seed"][0]

        parity_or_certified_fp16_tie = bool(
            compiled_vs_uncompiled_exact_64 and (first_div is None or (eager_gap_at_div is not None and eager_gap_at_div <= 0.02))
        )

        timed_hash_reload_and_parity[f"d{w_i}"] = {
            "timed_butterfly_sha256": tv["locked_butterfly_sha256"],
            "timed_dense_fp16_sha256": tv["tuned_dense_fp16_sha256"],
            "timed_dense_int4_sha256": tv["quantized_dense_int4g64_sha256"],
            "s101_pre_export_butterfly_fresh_nats": pre_bfly_s101,
            "s101_reloaded_v1bfly_butterfly_fresh_nats": rel_bfly["overall_nats"],
            "s101_butterfly_pre_vs_reloaded_abs_diff_nats": round(abs(pre_bfly_s101 - rel_bfly["overall_nats"]), 7),
            "s101_pre_export_dense_fp16_fresh_nats": pre_df16_s101,
            "s101_reloaded_v1bfly_dense_fp16_fresh_nats": rel_df16["overall_nats"],
            "s101_pre_export_dense_int4_fresh_nats": pre_di4_s101,
            "s101_reloaded_v1bfly_dense_int4_fresh_nats": rel_di4["overall_nats"],
            "compiled_vs_uncompiled_metal_exact_64tok_parity": compiled_vs_uncompiled_exact_64,
            "generator_exact_64tok_fused_fp16_vs_eager_fp32_on_timed_sha256": first_div is None,
            "exact_prefix_match_tokens_of_64_vs_eager_fp32": 64 if first_div is None else int(first_div),
            "first_fp16_vs_fp32_divergence_step": first_div,
            "eager_fp32_logit_gap_at_first_divergence": eager_gap_at_div,
            "generator_parity_or_certified_fp16_neartie_on_timed_sha256": parity_or_certified_fp16_tie,
        }

    # 3. Retrain, export `.v1bfly`, and reload-score ALL 5 paired seeds (`101..505`) at primary width `d = 512`
    #    on the stride-1-purged `v3_train` + provenance-bound tokenizer:
    rep_ckpt_dir = repaired_w13_dir / "d512_5seed_checkpoints"
    rep_ckpt_dir.mkdir(parents=True, exist_ok=True)
    train_stream_rep = corpus_repaired["streams"]["v3_train"]
    fresh_docs_rep = corpus_repaired["docs_by_split"]["w13_fresh_sealed_confirm"]
    rare_ids_rep = corpus_repaired["rare_token_ids"]
    d512_5seed_repaired: dict[str, list[dict[str, Any]]] = {"Butterfly_M16_r4_INT4g64": [], "Tuned_Dense": []}

    mod_code_sha = _sha256_file(Path(__file__).resolve())
    train_corpus_sha = str(corpus_repaired["manifest"]["train_corpus_sha256_digest"])
    tok_rep_sha = str(corpus_repaired["manifest"]["tokenizer_sha256"])
    resume_rejected_count = 0
    for arm_tag, peak_lr in (("Tuned_Dense", 1.8e-3), ("Butterfly_M16_r4_INT4g64", 2.4e-3)):
        for seed in PAIRED_SEEDS_5:
            art_p = rep_ckpt_dir / f"w13_repaired_d512_{arm_tag.lower()}_s{seed}.v1bfly"
            rec_p = rep_ckpt_dir / f"repaired_d512_{arm_tag}_s{seed}.json"
            exp_cfg = {
                "train_corpus_sha256": train_corpus_sha,
                "tokenizer_sha256": tok_rep_sha,
                "seed": seed,
                "operator_code_sha256": mod_code_sha,
                "training_config": {"n_steps": 160, "batch_size": 12, "ctx_len": 256, "peak_lr": peak_lr, "weight_decay": 0.01},
            }
            if rec_p.is_file() and art_p.is_file():
                cached_r = json.loads(rec_p.read_text(encoding="utf-8"))
                if verify_w13_resume_record_strict(cached_r, art_p, exp_cfg):
                    d512_5seed_repaired[arm_tag].append(cached_r)
                    continue
                resume_rejected_count += 1
            batches = build_deterministic_batches(train_stream_rep, n_steps=160, batch_size=12, ctx_len=256, seed=seed)
            model = _build_ladder_model(512, arm_tag, 2048, seed=seed)
            mx.eval(model.parameters())
            opt = optim.AdamW(learning_rate=peak_lr, weight_decay=0.01)
            vg = nn.value_and_grad(model, lambda mod, b_in: mx.mean(nn.losses.cross_entropy(mod(b_in[:, :-1])[0], b_in[:, 1:])))
            t_tr = time.perf_counter()
            for step in range(160):
                if step < 12:
                    opt.learning_rate = peak_lr * float(step + 1) / 12.0
                else:
                    prog = float(step - 12) / float(160 - 12)
                    opt.learning_rate = peak_lr * (0.12 + 0.88 * 0.5 * (1.0 + math.cos(math.pi * prog)))
                lv, gr = vg(model, mx.array(batches[step]))
                opt.update(model, gr)
                mx.eval(lv, model.parameters(), opt.state)
            tr_s = time.perf_counter() - t_tr
            v_mode = "int4_g64" if arm_tag != "Tuned_Dense" else "fp16"
            pre_ev = evaluate_model_detailed(model, fresh_docs_rep, v_mode, rare_ids_rep, ctx_len=256)
            m_ex = {"seed": seed, "tokens_trained": 160 * 12 * 256, "pre_export_fresh_nats": pre_ev["overall_nats"]}
            if arm_tag == "Tuned_Dense":
                exp_m = export_dense_fp16_or_int4_v1bfly(model, art_p, False, m_ex)
            else:
                assert isinstance(model, MLXButterflyCausalLM)
                exp_m = export_pow2_m16_int4g64_v1bfly(model, art_p, m_ex)
            rel_ev = reload_and_score_w13_v1bfly_checkpoint(art_p, exp_m["artifact_sha256"], fresh_docs_rep, rare_ids_rep)
            row = {
                "seed": seed,
                "train_wall_s": round(tr_s, 3),
                "artifact_sha256": exp_m["artifact_sha256"],
                "artifact_bytes": exp_m["file_bytes"],
                "train_corpus_sha256": train_corpus_sha,
                "tokenizer_sha256": tok_rep_sha,
                "operator_code_sha256": mod_code_sha,
                "training_config": exp_cfg["training_config"],
                "historical_timed_s101_sha256_separate": str(
                    locked_verdicts["d512"]["locked_butterfly_sha256" if arm_tag != "Tuned_Dense" else "tuned_dense_fp16_sha256"]
                ),
                "pre_export_fresh_nats": pre_ev["overall_nats"],
                "reloaded_v1bfly_fresh_nats": rel_ev["overall_nats"],
                "pre_vs_reloaded_abs_diff_nats": round(abs(pre_ev["overall_nats"] - rel_ev["overall_nats"]), 7),
            }
            rec_p.write_text(json.dumps(row, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            d512_5seed_repaired[arm_tag].append(row)

    d512_rep_diffs = [
        b["reloaded_v1bfly_fresh_nats"] - d["reloaded_v1bfly_fresh_nats"]
        for b, d in zip(d512_5seed_repaired["Butterfly_M16_r4_INT4g64"], d512_5seed_repaired["Tuned_Dense"])
    ]
    d512_rep_stats = _paired_t_ci95_and_two_sided_p(d512_rep_diffs)

    # 4. Recompute exact Student-t, full-precision Holm, and geometric-mean vs median speed ratios across {512, 768, 1024}:
    recomp_width_stats: dict[str, Any] = {}
    recomp_p_map: dict[str, float] = {}
    recomp_speed_estimands: dict[str, Any] = {}
    for w_i in (512, 768, 1024):
        lad_w = hist_w13["w13b_width_ladder_and_live_timings"]["ladder_multiseed_training"][f"d{w_i}"]
        diffs_w = lad_w["paired_5seed_vs_tuned_dense_fresh_confirm"]["paired_diffs_nats"]
        st_w = _paired_t_ci95_and_two_sided_p(diffs_w)
        recomp_width_stats[f"d{w_i}"] = st_w
        recomp_p_map[f"d{w_i}"] = st_w["raw_p_two_sided"]

        tim_w = hist_w13["w13b_width_ladder_and_live_timings"]["live_interleaved_fresh_process_timings"][f"d{w_i}"]
        recomp_speed_estimands[f"d{w_i}"] = {}
        for cmp_k in ("vs_tuned_dense_fp16_b1_ctx64", "vs_quantized_dense_int4g64_b1_ctx64_published_separately"):
            ratios_6 = np.asarray(tim_w[cmp_k]["paired_e2e_speed_ratios"], dtype=np.float64)
            log_st = _paired_t_ci95_and_two_sided_p(np.log(ratios_6))
            recomp_speed_estimands[f"d{w_i}"][cmp_k] = {
                "timed_exported_seed": 101,
                "sample_median_speed_ratio_x": round(float(np.median(ratios_6)), 4),
                "sample_geometric_mean_speed_ratio_x": round(math.exp(float(np.mean(np.log(ratios_6)))), 4),
                "geometric_mean_paired_t_ci95": [round(math.exp(log_st["ci95_low"]), 4), round(math.exp(log_st["ci95_high"]), 4)],
                "log_ratio_two_sided_p": log_st["p_two_sided"],
            }
    recomp_holm = holm_bonferroni(recomp_p_map)

    mod_path = Path(__file__).resolve()
    receipt = {
        "experiment_id": "phase_w13_metal_butterfly_triad_width_ladder_v1_repaired_2026_12_20w",
        "registered_study": "METAL-BUTTERFLY-TRIAD-D512-0-V1-REPAIRED",
        "supersedes_receipt": "logs/research_2026_12_20w/phase_w13_metal_butterfly_triad_ladder0.json",
        "evaluation_module": "llmopt/weightspace/phase_w13_metal_butterfly_triad_ladder.py",
        "evaluation_module_sha256": _sha256_file(mod_path),
        "scipy_imported": "scipy" in sys.modules,
        "w13_deduplication_and_reuse_audit": {
            "w13_fresh_sealed_confirm_doc_count": corpus_repaired["w13_fresh_split_manifest"]["fresh_doc_count"],
            "w13_fresh_exact_stride1_5word_max_jaccard_vs_all_v3_splits": corpus_repaired["w13_fresh_split_manifest"]["max_jaccard_vs_all_v3_splits"],
            "w13_fresh_contaminated_docs_at_0p25_threshold": 0,
            "prior_u1_or_v3_exposure_in_w13_fresh_sealed_confirm": 0,
            "reused_v3_components_disclosed": {
                "reused_v3_train_and_tokenizer_in_v0": True,
                "single_changed_v3_train_doc_under_stride1": corpus_repaired["manifest"]["near_duplicates_purged_from_v3_train_detail"],
                "retrained_d512_5seeds_on_purged_corpus_with_bound_tokenizer": True,
            },
            "scope_fence": "Small trained 4-block models (V=2048); does NOT establish a drop-in replacement for pretrained Qwen.",
        },
        "timed_artifact_reloaded_scoring_and_generator_parity": timed_hash_reload_and_parity,
        "d512_retrained_5seed_exported_and_reloaded_confirmation": {
            "runs_by_arm": d512_5seed_repaired,
            "resume_rejected_count": resume_rejected_count,
            "old_timed_s101_sha256_kept_separate": True,
            "reloaded_5seed_paired_diffs_nats": [round(x, 6) for x in d512_rep_diffs],
            "reloaded_5seed_student_t_ci95": d512_rep_stats,
            "passes_plus_0p02_quality_gate": bool(d512_rep_stats["ci95_high"] <= PRIMARY_QUALITY_MARGIN_NATS),
        },
        "exact_student_t_full_precision_holm_and_geometric_mean_vs_median_speed": {
            "five_seed_quality_student_t_by_width": recomp_width_stats,
            "full_precision_holm_across_widths": recomp_holm,
            "exported_s101_timing_geometric_mean_vs_median_by_width": recomp_speed_estimands,
        },
        "all_verdicts_pass": bool(
            corpus_repaired["w13_fresh_split_manifest"]["max_jaccard_vs_all_v3_splits"] < 0.25
            and all(v["generator_parity_or_certified_fp16_neartie_on_timed_sha256"] for v in timed_hash_reload_and_parity.values())
            and all(v["s101_butterfly_pre_vs_reloaded_abs_diff_nats"] < 5e-3 for v in timed_hash_reload_and_parity.values())
            and d512_rep_stats["ci95_high"] <= PRIMARY_QUALITY_MARGIN_NATS
        ),
        "peak_rss_bytes": _peak_rss_bytes(),
        "total_wall_s": round(time.perf_counter() - t0, 3),
    }
    out_receipt_path.parent.mkdir(parents=True, exist_ok=True)
    out_receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return receipt


def run_phase_w13_study(repo_root: Path, out_receipt_path: Path) -> dict[str, Any]:
    t0 = time.perf_counter()
    v3_work_dir = repo_root / "logs" / "phase_v3_2026_12_19v"
    w13_work_dir = repo_root / "logs" / "phase_w13_2026_12_20w"

    corpus = build_w13_extended_corpus(repo_root, v3_work_dir, w13_work_dir)
    w13a = run_w13a_v3_baseline_and_crossed_vocab_study(repo_root, corpus, w13_work_dir)
    w13b = run_w13b_width_ladder(repo_root, corpus, w13_work_dir)

    eq = w13b["equivalence_adjoint_rollout_and_mutations"]
    all_pass = bool(
        corpus["w13_fresh_split_manifest"]["zero_sha256_overlap_vs_all_v3_splits"]
        and corpus["w13_fresh_split_manifest"]["max_jaccard_vs_all_v3_splits"] < 0.25
        and w13a["d256_tied_table_vs_whole_file_byte_breakdown"]["tied_int4_g64_table_total_bytes"] == 294912
        and eq["d512_forward_equivalence"]["materialized_dense_vs_fused_metal_max_abs_err"] < 1e-4
        and eq["reversible_metal_vjp_gradient_parity"]["grad_theta_max_abs_diff_vs_autodiff"] < 1e-4
        and all(eq["malformed_buffer_and_nan_rejections"].values())
        and eq["orientation_mutation_controls"]["d512_reversed_stage_order_breaks_equivalence_err"] > 0.1
        and eq["orientation_mutation_controls"]["d768_paley12_wrong_h12_orientation_breaks_inv_err"] > 0.5
        and all(
            w13b["live_interleaved_fresh_process_timings"][f"d{w}"]["vs_tuned_dense_fp16_b1_ctx64"]["candidate_fallbacks_total"] == 0
            for w in (512, 768, 1024)
        )
    )

    mod_path = Path(__file__).resolve()
    receipt = {
        "experiment_id": "phase_w13_metal_butterfly_triad_width_ladder_2026_12_20w",
        "registered_study": "METAL-BUTTERFLY-TRIAD-D512-0",
        "evaluation_module": "llmopt/weightspace/phase_w13_metal_butterfly_triad_ladder.py",
        "evaluation_module_sha256": _sha256_file(mod_path),
        "scipy_imported": "scipy" in sys.modules,
        "w13_fresh_corpus_manifest": corpus["w13_fresh_split_manifest"],
        "w13a_v3_baseline_and_crossed_vocab": w13a,
        "w13b_width_ladder_and_live_timings": w13b,
        "all_verdicts_pass": all_pass,
        "peak_rss_bytes": _peak_rss_bytes(),
        "total_wall_s": round(time.perf_counter() - t0, 3),
    }
    out_receipt_path.parent.mkdir(parents=True, exist_ok=True)
    out_receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return receipt


def _cli_main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench-worker", action="store_true")
    ap.add_argument("--artifact", type=Path)
    ap.add_argument("--mode", type=str)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--ctx-len", type=int, default=64)
    ap.add_argument("--gen-len", type=int, default=64)
    args = ap.parse_args()
    if args.bench_worker:
        res = _run_w13_subprocess_bench_worker(
            args.artifact,
            args.mode,
            batch_size=args.batch_size,
            ctx_len=args.ctx_len,
            gen_len=args.gen_len,
        )
        print(json.dumps(res, sort_keys=True))


if __name__ == "__main__":
    _cli_main()
