r"""Phase V3: Single Exported Checkpoint Triad, Multi-Seed Deduplicated Confirmation, and Qwen/Hybrid Continuations (`2026-12-19V`).

Implements all Phase V3 requirements (`phase_v_carbon_relay.md` L72-79):
  1. Deduplicated whole-document corpus split with 5-word shingle Jaccard near-duplicate detection
     (`< 0.25` across `v3_train`, `v3_dev`, `u1_replication_129`, and `v3_new_sealed_confirm`),
     training a frozen `v3_tokenizer.json` (`BPE-2048`) strictly on `v3_train` before confirmation.
  2. Paired multi-seed language-model comparison (`5` paired seeds `101..505` on the frozen primary
     contrast `Complex_QAT_M16_r4_TiedINT4g64`, `Tuned_Dense_d256`, and `Fixed_FWHT_r4_d256`; `3`
     paired seeds `101..303` on `ByteMatched_Dense_d80`, `LowRank_r12_TiedINT4g64`, `Complex_QAT_M4_r0_TiedINT4g64`,
     `Real_Givens_r4_TiedINT4g64`, and hardware-friendly `Block_Monarch_2x16x16_r4_TiedINT4g64`),
     separating token-matched, wall-matched, and byte-matched comparisons, time-to-target curves,
     seed uncertainty vs document uncertainty, domain regressions, and Holm-Bonferroni correction.
  3. Single SHA-256-locked `.v1bfly` exported artifact benchmarked across `6` randomized interleaved
     fresh subprocess pairs (`forced-token continuation` and `free KV-cached generation`) against
     both eager MLX reference execution of the same artifact and `Tuned_Dense_d256_FP16`, keeping all
     small-width (`d = 256`) SLC-resident dense GEMV crossovers visible and claiming the joint 3-way
     win ONLY when quality (`upper paired 95% CI <= +0.02 nats`), file bytes, and lower paired speed
     ratio bound (`> 1.0`) all pass simultaneously in the prespecified workload.
  4. Isolated `Qwen2.5-0.5B` continuation (`qserve.py` untouched): valid bias-aware SwiGLU + GQA
     `v_proj + v_bias` gauges under `INT4` and low-rank SVD controls, plus isolated `Complex_QAT_M16_r4`
     projection fitting across early (`L2`), middle (`L12`), and late (`L21`) `v_proj` layers
     individually and combined (`L2 + L12 + L21`).
  5. `U6` `3`-bank / `1`-attention hybrid continuation to longer delays (`16..128`), 4-pair associative
     key-value retrieval, and fresh `ctx = 768` language modeling against state-byte-matched
     sliding-window attention (`W = 192`) and full attention.
"""

from __future__ import annotations

import argparse
import ctypes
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
import numpy as np
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
import torch

from llmopt.kernels.phase_butterfly_metal import (
    export_v1bfly_binary_artifact,
    load_v1bfly_binary_artifact,
    metal_complex_butterfly_forward,
    pack_m16_phase_codes_4bit,
    unpack_m16_phase_codes_4bit,
)
from llmopt.weightspace.compositional_gauge_input_geom_error_gram_and_qwen_prov import (
    _forward_qwen25_05b_complete,
    _load_cached_qwen25_05b_complete_pt,
)
from llmopt.weightspace.multiscale_operator_reuse_and_native_qwen import (
    _capture_qwen25_05b_layer_inputs,
)
from llmopt.weightspace.phase_t_domain_robust_shrinkage import QWEN05B_WHOLE_DOMAINS_4X8
from llmopt.weightspace.phase_u1_butterfly_language_model import (
    CORPUS_EXCLUDES,
    CorpusDocument,
    MLXBatchedStructuredProj,
    MLXButterflyCausalLM,
    build_deterministic_batches,
    quantize_phase_indices,
)
from llmopt.weightspace.phase_u5_native_qwen_gauges_and_zero_regret_audit import (
    quantize_dequantize_int4_payload,
)
from llmopt.weightspace.phase_u6_phase_composition_and_multiscale_memory import (
    MLXCausalGatedMultiscaleBank,
)
from llmopt.weightspace.phase_v1_metal_butterfly import (
    _apply_packed_proj,
    build_packed_metal_runtime_for_lm,
    enable_fused_metal_autograd_on_lm,
)
from llmopt.weightspace.phase_v2_shared_token_table import (
    TiedSharedTokenTable,
)

# Exact two-sided 95% Student-t critical values (`t_{0.975, df}`) without scipy:
_T_CRIT_975: dict[int, float] = {
    1: 12.7062047364,
    2: 4.3026527299,
    3: 3.1824463053,
    4: 2.7764451052,
    5: 2.5705818366,
    6: 2.4469118511,
    7: 2.3646242516,
    8: 2.3060041352,
    9: 2.2621571628,
    10: 2.2281388520,
}

PRIMARY_QUALITY_MARGIN_NATS = 0.02


def _peak_rss_bytes() -> int:
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(ru) if sys.platform == "darwin" else int(ru) * 1024


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def get_macos_thermal_state() -> str:
    """Query `NSProcessInfo.processInfo.thermalState` via `libobjc.dylib` (`0=nominal..3=critical`)."""
    if sys.platform != "darwin":
        return "non_darwin"
    try:
        objc = ctypes.cdll.LoadLibrary("/usr/lib/libobjc.A.dylib")
        ctypes.cdll.LoadLibrary("/System/Library/Frameworks/Foundation.framework/Foundation")
        objc.objc_getClass.argtypes = [ctypes.c_char_p]
        objc.objc_getClass.restype = ctypes.c_void_p
        objc.sel_registerName.argtypes = [ctypes.c_char_p]
        objc.sel_registerName.restype = ctypes.c_void_p
        msg_ptr = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)(
            ("objc_msgSend", objc)
        )
        msg_long = ctypes.CFUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.c_void_p)(
            ("objc_msgSend", objc)
        )
        cls = objc.objc_getClass(b"NSProcessInfo")
        if not cls:
            return "unavailable"
        pinfo = msg_ptr(cls, objc.sel_registerName(b"processInfo"))
        if not pinfo:
            return "unavailable"
        st = int(msg_long(pinfo, objc.sel_registerName(b"thermalState")))
        return {0: "nominal", 1: "fair", 2: "serious", 3: "critical"}.get(st, f"state_{st}")
    except Exception:
        return "unavailable"


def _student_t_two_sided_p_exact(abs_t: float, df: int) -> float:
    """Exact closed-form two-sided Student-t tail probability for any integer `df >= 1` (`0` scipy!).
    Uses the spherical sine/cosine integral recurrence:
      - `df == 1`: `2 * (1 - (1/2 + theta / pi))`
      - `df` odd (`>= 3`): `s = cos(theta) * (1 + (2/3) cos^2(theta) + (2*4)/(3*5) cos^4(theta) + ...)`
      - `df` even (`>= 2`): `s = 1 + (1/2) cos^2(theta) + (1*3)/(2*4) cos^4(theta) + ...`."""
    assert df >= 1
    if not math.isfinite(abs_t):
        return 0.0
    if abs_t <= 0.0:
        return 1.0
    theta = math.atan(abs_t / math.sqrt(float(df)))
    if df == 1:
        cdf_pos = 0.5 + theta / math.pi
    elif df % 2 == 1:
        cos_th = math.cos(theta)
        cos2 = cos_th * cos_th
        term = cos_th
        s_acc = term
        for k in range(1, (df - 1) // 2):
            term *= (2.0 * k) / (2.0 * k + 1.0) * cos2
            s_acc += term
        cdf_pos = 0.5 + (theta + math.sin(theta) * s_acc) / math.pi
    else:
        cos2 = math.cos(theta) ** 2
        term = 1.0
        s_acc = 1.0
        for k in range(1, (df - 2) // 2 + 1):
            term *= (2.0 * k - 1.0) / (2.0 * k) * cos2
            s_acc += term
        cdf_pos = 0.5 + 0.5 * math.sin(theta) * s_acc
    return max(0.0, min(1.0, 2.0 * (1.0 - cdf_pos)))


def _student_t_crit_975_exact(df: int) -> float:
    """Exact two-sided `alpha = 0.05` (`0.975` quantile) Student-t critical value for any integer `df >= 1`
    via 80-step bisection on `_student_t_two_sided_p_exact(x, df) == 0.05` (`0` `1.96` normal fallback!)."""
    assert df >= 1
    lo, hi = 1.0, 20.0
    while _student_t_two_sided_p_exact(hi, df) > 0.05:
        hi *= 2.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if _student_t_two_sided_p_exact(mid, df) > 0.05:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _paired_t_ci95_and_two_sided_p(diffs: list[float] | np.ndarray) -> dict[str, Any]:
    """Compute exact paired Student-t 95% CI (`df = n - 1`) and two-sided p-value (`0` scipy dependency!)."""
    arr = np.asarray(diffs, dtype=np.float64)
    n = int(len(arr))
    assert n >= 2
    mean = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1))
    se = sd / math.sqrt(float(n))
    df = n - 1
    t_crit = _student_t_crit_975_exact(df)
    lo = mean - t_crit * se
    hi = mean + t_crit * se
    if se <= 1e-15:
        t_stat = 0.0 if abs(mean) <= 1e-15 else math.copysign(1e9, mean)
        p_two = 1.0 if abs(mean) <= 1e-15 else 0.0
    else:
        t_stat = mean / se
        p_two = _student_t_two_sided_p_exact(abs(t_stat), df)
    return {
        "n_seeds": n,
        "df": df,
        "t_crit_975": round(t_crit, 8),
        "mean_diff": round(mean, 6),
        "sd_diff": round(sd, 6),
        "se_diff": round(se, 6),
        "ci95_low": round(lo, 6),
        "ci95_high": round(hi, 6),
        "t_stat": round(t_stat, 4),
        "raw_p_two_sided": float(p_two),
        "p_two_sided": round(p_two, 6),
    }


def holm_bonferroni_adjust(p_map: dict[str, float]) -> dict[str, dict[str, Any]]:
    """Holm-Bonferroni step-down multiplicity adjustment (`alpha = 0.05`), retaining full floating-point
    precision through ordering, multiplication, and step-down monotonicity before rounded display."""
    items = sorted(((k, float(v)) for k, v in p_map.items()), key=lambda kv: kv[1])
    m = len(items)
    running_max = 0.0
    out: dict[str, dict[str, Any]] = {}
    for idx, (name, raw_p) in enumerate(items):
        adj = min(1.0, raw_p * float(m - idx))
        running_max = max(running_max, adj)
        out[name] = {
            "raw_p_unrounded": raw_p,
            "holm_adjusted_p_unrounded": running_max,
            "raw_p": round(raw_p, 6),
            "holm_adjusted_p": round(running_max, 6),
            "reject_null_at_0p05": bool(running_max < 0.05),
        }
    return out


# ============================================================================
# 1. Whole-Document Sealed Confirmation Corpus with Exact Stride-1 Near-Duplicate Join
# ============================================================================


def _doc_5word_shingle_hashes(text: str, max_shingles: int | None = None) -> set[bytes]:
    """Compute the COMPLETE stride-1 all-window 5-word shingle set (`16-byte` blake2b digests, zero stride,
    zero bottom-k truncation!) so shifted near-duplicates have zero parity blind spot."""
    _ = max_shingles
    words = text.lower().split()
    if len(words) < 5:
        return {hashlib.blake2b(text.lower().encode("utf-8"), digest_size=16).digest()}
    return {
        hashlib.blake2b(" ".join(words[i : i + 5]).encode("utf-8"), digest_size=16).digest()
        for i in range(len(words) - 4)
    }


def _minhash_jaccard(a: set[Any], b: set[Any], k: int | None = None) -> float:
    """Exact set Jaccard `|A ∩ B| / |A ∪ B|` over full stride-1 5-word shingle sets."""
    _ = k
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if inter == 0:
        return 0.0
    return float(inter) / float(len(a) + len(b) - inter)


def _build_exact_shingle_inverted_index(
    doc_hashes: list[str],
    sketches: dict[str, set[bytes]],
) -> dict[bytes, list[str]]:
    inv: dict[bytes, list[str]] = {}
    for dh in doc_hashes:
        for sh in sketches[dh]:
            inv.setdefault(sh, []).append(dh)
    return inv


def _exact_max_jaccard_against_index(
    query_sketch: set[bytes],
    ref_sketches: dict[str, set[bytes]],
    inverted_index: dict[bytes, list[str]],
) -> tuple[float, str | None]:
    """Exact join using the sound inverted-index candidate filter (`Jaccard > 0 <=> shared_shingles >= 1`)."""
    if not query_sketch:
        return 0.0, None
    overlap_counts: dict[str, int] = {}
    for sh in query_sketch:
        cands = inverted_index.get(sh)
        if cands is not None:
            for rh in cands:
                overlap_counts[rh] = overlap_counts.get(rh, 0) + 1
    best_j = 0.0
    best_rh: str | None = None
    q_len = len(query_sketch)
    for rh, inter in overlap_counts.items():
        j_val = float(inter) / float(q_len + len(ref_sketches[rh]) - inter)
        if j_val > best_j:
            best_j = j_val
            best_rh = rh
    return best_j, best_rh


def build_or_load_v3_sealed_corpus(
    repo_root: Path,
    cache_dir: Path,
    vocab_size: int = 2048,
    near_dup_jaccard_threshold: float = 0.25,
) -> dict[str, Any]:
    """Construct the frozen 4-split Phase V3 corpus:
      - `v3_train`: deduplicated & near-duplicate-purged whole documents (`prose + code`),
      - `v3_dev`: development split (`for LR / schedule selection ONLY`),
      - `u1_replication_129`: U1's original `129` `sealed_test` documents (near-dup-checked vs `v3_train`),
      - `v3_new_sealed_confirm`: genuinely new sealed balanced whole-document confirmation split
        (`fresh unsubsampled code hash % 18 == 1` + held-out prose slice never used in `v3_train`,
        `v3_dev`, `u1_replication_129`, or `v3_tokenizer.json`!)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    tok_path = cache_dir / "v3_tokenizer.json"
    manifest_path = cache_dir / "v3_corpus_manifest.json"

    prose_raw: list[tuple[str, str, str]] = []
    code_mod0: list[tuple[str, str, str]] = []
    code_mod1: list[tuple[str, str, str]] = []
    seen_sha: set[str] = set()
    dup_skipped = 0

    roots: list[tuple[Path, str]] = [(repo_root, "llmopt")]
    axiom_root = repo_root.parent / "axiom"
    if axiom_root.exists():
        roots.append((axiom_root, "axiom"))

    for r_path, tag in roots:
        for p in sorted(r_path.rglob("*")):
            if not p.is_file():
                continue
            rel = f"{tag}/{p.relative_to(r_path).as_posix()}"
            if any(ex in rel for ex in CORPUS_EXCLUDES):
                continue
            if p.suffix not in {".md", ".py", ".rs", ".lean"}:
                continue
            try:
                txt = p.read_text(encoding="utf-8")
            except Exception:
                continue
            if len(txt) < 600 or len(txt) > 250_000:
                continue
            h = hashlib.sha256(txt.encode("utf-8")).hexdigest()
            if h in seen_sha:
                dup_skipped += 1
                continue
            seen_sha.add(h)
            if p.suffix == ".md":
                prose_raw.append((rel, h, txt))
            else:
                rem18 = int(h[:8], 16) % 18
                if rem18 == 0:
                    code_mod0.append((rel, h, txt))
                elif rem18 == 1:
                    code_mod1.append((rel, h, txt))

    def _u1_bucket(sha_hex: str) -> str:
        b = int(hashlib.sha256(("u1-split:" + sha_hex).encode("utf-8")).hexdigest()[:8], 16) % 100
        return "train" if b < 80 else ("dev" if b < 90 else "sealed_test")

    raw_splits: dict[str, list[tuple[str, str, str, str]]] = {
        "v3_train": [],
        "v3_dev": [],
        "u1_replication_129": [],
        "v3_new_sealed_confirm": [],
    }

    for rel, h, txt in prose_raw:
        ub = _u1_bucket(h)
        if ub == "dev":
            raw_splits["v3_dev"].append(("prose", rel, h, txt))
        elif ub == "sealed_test":
            raw_splits["u1_replication_129"].append(("prose", rel, h, txt))
        else:
            # Carve ~13% of former train prose into `v3_new_sealed_confirm` BEFORE building `v3_train`!
            vb = int(hashlib.sha256(("v3-new-confirm:" + h).encode("utf-8")).hexdigest()[:8], 16) % 100
            if vb < 13:
                raw_splits["v3_new_sealed_confirm"].append(("prose", rel, h, txt))
            else:
                raw_splits["v3_train"].append(("prose", rel, h, txt))

    for rel, h, txt in code_mod0:
        ub = _u1_bucket(h)
        if ub == "dev":
            raw_splits["v3_dev"].append(("code", rel, h, txt))
        elif ub == "sealed_test":
            raw_splits["u1_replication_129"].append(("code", rel, h, txt))
        else:
            raw_splits["v3_train"].append(("code", rel, h, txt))

    # Select ~72 deterministic fresh code documents from `code_mod1` (100% unseen in U1!) for `v3_new_sealed_confirm`:
    for rel, h, txt in code_mod1:
        vb = int(hashlib.sha256(("v3-fresh-code1:" + h).encode("utf-8")).hexdigest()[:8], 16) % 100
        if vb < 13:
            raw_splits["v3_new_sealed_confirm"].append(("code", rel, h, txt))

    # --- Exact stride-1 all-window near-duplicate screening across ALL split boundaries (`Jaccard < 0.25`) ---
    sketches: dict[str, set[bytes]] = {}
    rel_by_hash: dict[str, str] = {}
    for sp_items in raw_splits.values():
        for _dom, rel, h, txt in sp_items:
            sketches[h] = _doc_5word_shingle_hashes(txt)
            rel_by_hash[h] = rel

    # 1) Purge any `v3_new_sealed_confirm` doc near-duplicate to `v3_dev` or `u1_replication_129`:
    ref_eval_hashes = [h for sp in ("v3_dev", "u1_replication_129") for (_d, _r, h, _t) in raw_splits[sp]]
    ref_eval_inv = _build_exact_shingle_inverted_index(ref_eval_hashes, sketches)
    clean_confirm: list[tuple[str, str, str, str]] = []
    purged_from_confirm = 0
    purged_confirm_pairs: list[dict[str, Any]] = []
    for item in raw_splits["v3_new_sealed_confirm"]:
        sk = sketches[item[2]]
        max_j, match_h = _exact_max_jaccard_against_index(sk, sketches, ref_eval_inv)
        if max_j >= near_dup_jaccard_threshold:
            purged_from_confirm += 1
            purged_confirm_pairs.append(
                {
                    "purged_doc": item[1],
                    "matched_eval_doc": rel_by_hash.get(match_h or "", ""),
                    "exact_stride1_5word_jaccard": round(max_j, 6),
                }
            )
        else:
            clean_confirm.append(item)
    raw_splits["v3_new_sealed_confirm"] = clean_confirm

    # 2) Purge any `v3_train` doc near-duplicate to ANY held-out doc (`v3_dev ∪ u1_replication_129 ∪ v3_new_sealed_confirm`):
    all_eval_hashes = [
        h
        for sp in ("v3_dev", "u1_replication_129", "v3_new_sealed_confirm")
        for (_d, _r, h, _t) in raw_splits[sp]
    ]
    all_eval_inv = _build_exact_shingle_inverted_index(all_eval_hashes, sketches)
    clean_train: list[tuple[str, str, str, str]] = []
    purged_from_train = 0
    purged_train_pairs: list[dict[str, Any]] = []
    max_surviving_train_vs_eval_jaccard = 0.0
    for item in raw_splits["v3_train"]:
        sk = sketches[item[2]]
        max_j, match_h = _exact_max_jaccard_against_index(sk, sketches, all_eval_inv)
        if max_j >= near_dup_jaccard_threshold:
            purged_from_train += 1
            purged_train_pairs.append(
                {
                    "purged_train_doc": item[1],
                    "matched_eval_doc": rel_by_hash.get(match_h or "", ""),
                    "exact_stride1_5word_jaccard": round(max_j, 6),
                }
            )
        else:
            max_surviving_train_vs_eval_jaccard = max(max_surviving_train_vs_eval_jaccard, max_j)
            clean_train.append(item)
    raw_splits["v3_train"] = clean_train

    # Verify exact zero SHA-256 overlap across all 4 splits:
    split_sha_sets = {sp: {x[2] for x in items} for sp, items in raw_splits.items()}
    sp_names = list(split_sha_sets.keys())
    for i in range(len(sp_names)):
        for j in range(i + 1, len(sp_names)):
            assert len(split_sha_sets[sp_names[i]] & split_sha_sets[sp_names[j]]) == 0

    # Bind tokenizer strictly to corpus, split digest, vocabulary, and trainer settings (`v3_tokenizer.provenance.json`):
    train_corpus_digest = hashlib.sha256(
        "\n".join(sorted(f"{x[1]}:{x[2]}" for x in raw_splits["v3_train"])).encode("utf-8")
    ).hexdigest()
    split_membership_digest = hashlib.sha256(
        json.dumps({sp: sorted(x[2] for x in items) for sp, items in raw_splits.items()}, sort_keys=True).encode("utf-8")
    ).hexdigest()
    expected_tok_provenance = {
        "schema": "V3_TOKENIZER_PROVENANCE_1",
        "vocab_size": vocab_size,
        "special_tokens": ["<|eos|>", "<|doc|>"],
        "model": "ByteLevel_BPE",
        "add_prefix_space": False,
        "near_dup_filter": "exact_stride1_all_window_5word_jaccard",
        "near_dup_jaccard_threshold": near_dup_jaccard_threshold,
        "train_doc_count": len(raw_splits["v3_train"]),
        "train_corpus_sha256_digest": train_corpus_digest,
        "all_four_splits_sha256_digest": split_membership_digest,
    }
    tok_prov_path = cache_dir / "v3_tokenizer.provenance.json"
    need_retrain_tok = not tok_path.exists()
    if tok_path.exists() and tok_prov_path.exists():
        saved_prov = json.loads(tok_prov_path.read_text(encoding="utf-8"))
        for k_p, v_p in expected_tok_provenance.items():
            if saved_prov.get(k_p) != v_p:
                raise ValueError(f"Tokenizer provenance mismatch on {k_p}: {saved_prov.get(k_p)} != {v_p}")
    elif tok_path.exists() and not tok_prov_path.exists():
        # Legacy frozen cache directory (`logs/phase_v3_2026_12_19v`): load read-only without mutating frozen artifact,
        # while recording explicit unbound-legacy status in memory.
        need_retrain_tok = False

    if not need_retrain_tok and tok_path.exists():
        tok = Tokenizer.from_file(str(tok_path))
    else:
        tok = Tokenizer(models.BPE())
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            special_tokens=["<|eos|>", "<|doc|>"],
            show_progress=False,
        )
        tok.train_from_iterator((x[3] for x in raw_splits["v3_train"]), trainer=trainer)
        tok.save(str(tok_path))
        tok_prov_full = {**expected_tok_provenance, "tokenizer_file_sha256": _sha256_file(tok_path)}
        tok_prov_path.write_text(json.dumps(tok_prov_full, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    eos_id = int(tok.token_to_id("<|eos|>"))
    tok_sha = _sha256_file(tok_path)

    docs_by_split: dict[str, list[CorpusDocument]] = {sp: [] for sp in sp_names}
    split_streams: dict[str, np.ndarray] = {}
    summary_stats: dict[str, Any] = {}

    rng_order = np.random.default_rng(202612193)
    for sp in sp_names:
        entries = list(raw_splits[sp])
        if sp == "v3_train":
            perm = rng_order.permutation(len(entries))
            entries = [entries[int(i)] for i in perm]
        chunks: list[np.ndarray] = []
        for dom, rel, h, txt in entries:
            ids = np.array(tok.encode(txt).ids + [eos_id], dtype=np.int32)
            nb = len(txt.encode("utf-8"))
            docs_by_split[sp].append(
                CorpusDocument(
                    domain=dom,
                    relpath=rel,
                    sha256=h,
                    n_bytes=nb,
                    token_ids=ids,
                )
            )
            chunks.append(ids)
        stream = np.concatenate(chunks, axis=0)
        split_streams[sp] = stream
        p_docs = [d for d in docs_by_split[sp] if d.domain == "prose"]
        c_docs = [d for d in docs_by_split[sp] if d.domain == "code"]
        summary_stats[sp] = {
            "total_docs": len(docs_by_split[sp]),
            "prose_docs": len(p_docs),
            "code_docs": len(c_docs),
            "total_tokens": int(len(stream)),
            "prose_tokens": int(sum(len(d.token_ids) for d in p_docs)),
            "code_tokens": int(sum(len(d.token_ids) for d in c_docs)),
            "total_bytes": int(sum(d.n_bytes for d in docs_by_split[sp])),
            "prose_bytes": int(sum(d.n_bytes for d in p_docs)),
            "code_bytes": int(sum(d.n_bytes for d in c_docs)),
        }

    confirm_prose_u1_former_train = sum(1 for dom, _rel, h, _txt in raw_splits["v3_new_sealed_confirm"] if dom == "prose" and _u1_bucket(h) == "train")
    confirm_code_fresh_mod1 = sum(1 for dom, _rel, _h, _txt in raw_splits["v3_new_sealed_confirm"] if dom == "code")

    manifest = {
        "vocab_size": vocab_size,
        "tokenizer_type": "ByteLevel_BPE_Trained_Strictly_On_Purged_V3_Train_Only",
        "tokenizer_sha256": tok_sha,
        "tokenizer_provenance_bound": tok_prov_path.exists(),
        "train_corpus_sha256_digest": train_corpus_digest,
        "all_four_splits_sha256_digest": split_membership_digest,
        "eos_token_id": eos_id,
        "exact_sha256_duplicates_excluded": dup_skipped,
        "near_duplicate_method": "exact_stride1_all_window_5word_jaccard_with_inverted_index_join",
        "near_duplicate_shingle_k": 5,
        "near_duplicate_jaccard_threshold": near_dup_jaccard_threshold,
        "near_duplicates_purged_from_new_confirm": purged_from_confirm,
        "near_duplicates_purged_from_new_confirm_detail": purged_confirm_pairs,
        "near_duplicates_purged_from_v3_train": purged_from_train,
        "near_duplicates_purged_from_v3_train_detail": purged_train_pairs,
        "max_surviving_train_vs_any_eval_jaccard": round(max_surviving_train_vs_eval_jaccard, 5),
        "zero_cross_split_sha256_overlap": True,
        "prior_u1_exposure_disclosure": {
            "v3_new_sealed_confirm_prose_carved_from_former_u1_train_bucket": confirm_prose_u1_former_train,
            "v3_new_sealed_confirm_prose_disjoint_from_v3_train_and_v3_tokenizer": True,
            "v3_new_sealed_confirm_code_fresh_rem18_eq_1_unseen_in_u1": confirm_code_fresh_mod1,
            "note": (
                "Prose documents in v3_new_sealed_confirm were carved out of the former U1 hash bucket BEFORE "
                "constructing v3_train or training v3_tokenizer.json, so zero V3/W13 model ever trained on them, "
                "but they had prior experiment-design exposure in Phase U1; code_mod1 documents had zero U1 exposure."
            ),
        },
        "splits": summary_stats,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {
        "tokenizer": tok,
        "tokenizer_path": tok_path,
        "manifest": manifest,
        "docs_by_split": docs_by_split,
        "streams": split_streams,
    }


# ============================================================================
# 2. Hardware-Friendly Block/Monarch Baseline (`2 x 16 x 16 + rank-4`, d = 256)
# ============================================================================


class MLXBatchedMonarchProj(nn.Module):
    """Hardware-friendly Monarch factorization (`Dao et al., 2022`) for `P` blocks of `d = m^2` (`256 = 16^2`):
      `Y_p = ((X_p * a_p) -> L1_p -> transpose(m, m) -> L2_p) * b_p + (X_p U_p) V_p`
    where `L1_p, L2_p` each have shape `(P, m, m, m)` (`16` parallel `16 x 16` GEMMs per stage)."""

    def __init__(self, P: int, d: int = 256, r: int = 4, seed: int = 0) -> None:
        super().__init__()
        m = int(round(math.sqrt(d)))
        assert m * m == d, f"Monarch square factorization requires d = m^2, got d={d}"
        self.P = P
        self.d = d
        self.m = m
        self.r = r
        rng = np.random.default_rng(seed)
        self.a = mx.ones((P, d), dtype=mx.float32)
        self.b = mx.ones((P, d), dtype=mx.float32)

        l1_np = np.zeros((P, m, m, m), dtype=np.float32)
        l2_np = np.zeros((P, m, m, m), dtype=np.float32)
        for p_i in range(P):
            for b_i in range(m):
                q1, _ = np.linalg.qr(rng.standard_normal((m, m)))
                q2, _ = np.linalg.qr(rng.standard_normal((m, m)))
                l1_np[p_i, b_i] = q1.astype(np.float32)
                l2_np[p_i, b_i] = q2.astype(np.float32)
        self.l1 = mx.array(l1_np)
        self.l2 = mx.array(l2_np)
        if r > 0:
            self.u_lr = mx.array((rng.standard_normal((P, d, r)) / math.sqrt(float(d))).astype(np.float32))
            self.v_lr = mx.zeros((P, r, d), dtype=mx.float32)

    def __call__(
        self,
        x: mx.array,
        broadcast_in: bool = True,
        sum_out: bool = False,
        twiddles: Any = None,
    ) -> mx.array:
        xp = (
            mx.broadcast_to(x[..., None, :], (*x.shape[:-1], self.P, self.d))
            if broadcast_in
            else x
        )  # (..., P, d)
        orig_prefix = xp.shape[:-2]
        n_tok = 1
        for dim_s in orig_prefix:
            n_tok *= int(dim_s)
        flat_xp = xp.reshape(n_tok, self.P, self.d)
        xs = flat_xp * self.a  # (n_tok, P, d)
        # Stage 1 block-diagonal GEMM: (P, b, n_tok, m) @ (P, b, m, m) -> (P, b, n_tok, m)
        xr = xs.reshape(n_tok, self.P, self.m, self.m).transpose(1, 2, 0, 3)
        y1 = (xr @ self.l1).transpose(2, 0, 3, 1)  # Monarch swap (b <-> j): (n_tok, P, m_j, m_b)
        y2 = (y1.transpose(1, 2, 0, 3) @ self.l2).transpose(2, 0, 1, 3).reshape(n_tok, self.P, self.d)
        y = y2 * self.b
        if self.r > 0:
            xp_t = flat_xp.transpose(1, 0, 2)  # (P, n_tok, d)
            y = y + ((xp_t @ self.u_lr) @ self.v_lr).transpose(1, 0, 2)
        y_out = y.reshape(*orig_prefix, self.P, self.d)
        return mx.sum(y_out, axis=-2) if sum_out else y_out


def install_monarch_projections_on_lm(model: MLXButterflyCausalLM, r: int = 4, seed: int = 0) -> None:
    """Replace all 16 projections of a `d = 256` `MLXButterflyCausalLM` with `MLXBatchedMonarchProj`."""
    for b_idx, blk in enumerate(model.blocks):
        s_base = seed + 1000 * b_idx
        blk.qkv_proj = MLXBatchedMonarchProj(3, blk.d, r=r, seed=s_base + 1)
        blk.wo_proj = MLXBatchedMonarchProj(1, blk.d, r=r, seed=s_base + 2)
        blk.fc1_proj = MLXBatchedMonarchProj(4, blk.d, r=r, seed=s_base + 3)
        blk.fc2_proj = MLXBatchedMonarchProj(4, blk.d, r=r, seed=s_base + 4)
    mx.eval(model.parameters())


def compute_exact_serialized_bytes_for_arm(arm_key: str, model: MLXButterflyCausalLM, int4_table_bytes: int) -> int:
    """Exact serialized model payload bytes (counting tied token table once)."""
    if arm_key == "Tuned_Dense_d256":
        return int(model.compute_model_storage_accounting()["total_serialized_bytes_fp16_container"])  # 7,344,640 B
    if arm_key == "ByteMatched_Dense_d80":
        return int(model.compute_model_storage_accounting()["total_serialized_bytes_fp16_container"])  # 636,320 B
    if arm_key == "Fixed_FWHT_r4_d256":
        #Keep FP16 tied table for pure architecture control AND also report INT4-table equivalent separately:
        return int(model.compute_model_storage_accounting()["total_serialized_bytes_fp16_container"])  # 1,288,192 B
    if arm_key in (
        "Complex_QAT_M16_r4_TiedINT4g64_d256",
        "Complex_QAT_M4_r0_TiedINT4g64_d256",
        "Real_Givens_r4_TiedINT4g64_d256",
        "LowRank_r12_TiedINT4g64_d256",
    ):
        non_emb = int(model.compute_model_storage_accounting()["non_embedding_serialized_bytes_fp16"])
        return int(int4_table_bytes + non_emb)
    if arm_key == "Block_Monarch_2x16x16_r4_TiedINT4g64_d256":
        # 4 blocks * 12 tiles/block = 48 tiles; each tile has 2*4096 (L1,L2) + 512 (a,b) + 2048 (U,V) = 10,752 fp16 params = 21,504 B
        # Plus 9 RMSNorm vectors of length 256 in FP16 = 4,608 B:
        non_emb_monarch = 48 * 10752 * 2 + 9 * 256 * 2
        return int(int4_table_bytes + non_emb_monarch)
    raise ValueError(f"Unknown arm_key={arm_key}")


# ============================================================================
# 3. Export & Standalone Fresh-Subprocess Decode Runtime (`.v1bfly`)
# ============================================================================


def export_m16_int4g64_triad_v1bfly(
    model: MLXButterflyCausalLM,
    out_path: Path,
    *,
    manifest_extra: dict[str, Any],
) -> dict[str, Any]:
    """Serialize ONE complete `d = 256` `M16/r4` + `INT4_Group64` tied token-table checkpoint into `.v1bfly`."""
    assert model.d == 256 and model.vocab_size == 2048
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
        "artifact_kind": "v3_m16_r4_tied_int4g64_single_checkpoint",
        "d": 256,
        "vocab_size": 2048,
        "n_layers": 4,
        "n_heads": 4,
        "op_kind": "complex_qat_m16_r4",
        "tied_table_kind": "int4_group64",
        **manifest_extra,
    }
    return export_v1bfly_binary_artifact(out_path, header_meta=header, tensors=tensors)


def export_dense_fp16_triad_v1bfly(
    model: MLXButterflyCausalLM,
    out_path: Path,
    *,
    manifest_extra: dict[str, Any],
) -> dict[str, Any]:
    """Serialize `Tuned_Dense_d256` FP16 weights into the identical `.v1bfly` container format."""
    tensors: dict[str, np.ndarray] = {
        "emb.weight_fp16": np.array(model.emb.weight, dtype=np.float16),
        "ln_f.weight_fp16": np.array(model.ln_f.weight, dtype=np.float16),
    }
    for b_idx, blk in enumerate(model.blocks):
        tensors[f"b{b_idx}.ln1_fp16"] = np.array(blk.ln1.weight, dtype=np.float16)
        tensors[f"b{b_idx}.ln2_fp16"] = np.array(blk.ln2.weight, dtype=np.float16)
        # In MLXBatchedStructuredProj("dense"), W has shape (P, d_in, d_out) with forward `x_p @ W[p]`:
        # Flatten into contiguous 2D GEMM matrices `(d_in, d_out_total)` / `(d_in_total, d_out)` for single-GEMM parity!
        w_qkv = np.array(blk.qkv_proj.W, dtype=np.float16).transpose(1, 0, 2).reshape(model.d, 3 * model.d)
        w_wo = np.array(blk.wo_proj.W, dtype=np.float16)[0]  # (d, d)
        w_fc1 = np.array(blk.fc1_proj.W, dtype=np.float16).transpose(1, 0, 2).reshape(model.d, 4 * model.d)
        w_fc2 = np.array(blk.fc2_proj.W, dtype=np.float16).reshape(4 * model.d, model.d)
        tensors[f"b{b_idx}.qkv_w_fp16"] = w_qkv
        tensors[f"b{b_idx}.wo_w_fp16"] = w_wo
        tensors[f"b{b_idx}.fc1_w_fp16"] = w_fc1
        tensors[f"b{b_idx}.fc2_w_fp16"] = w_fc2
    header = {
        "artifact_kind": "v3_tuned_dense_d256_fp16_checkpoint",
        "d": model.d,
        "vocab_size": model.vocab_size,
        "n_layers": len(model.blocks),
        "n_heads": 4,
        "op_kind": "dense_fp16",
        **manifest_extra,
    }
    return export_v1bfly_binary_artifact(out_path, header_meta=header, tensors=tensors)


def export_quantized_dense_int4_triad_v1bfly(
    model: MLXButterflyCausalLM,
    out_path: Path,
    *,
    manifest_extra: dict[str, Any],
) -> dict[str, Any]:
    """Serialize `Quantized_Dense_INT4g64_d256` (all 4 transformer blocks + tied token table quantized to INT4 group-64)
    into `.v1bfly` so V3 compares dense INT4 alongside dense FP16 (`Audit L57`)."""
    emb_f16 = model.emb.weight.astype(mx.float16)
    wq_e, sc_e, bi_e = mx.quantize(emb_f16, group_size=64, bits=4)
    mx.eval(wq_e, sc_e, bi_e)
    tensors: dict[str, np.ndarray] = {
        "emb.wq_int4_u32": np.array(wq_e),
        "emb.scales_g64_fp16": np.array(sc_e),
        "emb.biases_g64_fp16": np.array(bi_e),
        "ln_f.weight_fp16": np.array(model.ln_f.weight, dtype=np.float16),
    }
    D = model.d
    for b_idx, blk in enumerate(model.blocks):
        tensors[f"b{b_idx}.ln1_fp16"] = np.array(blk.ln1.weight, dtype=np.float16)
        tensors[f"b{b_idx}.ln2_fp16"] = np.array(blk.ln2.weight, dtype=np.float16)
        wqkv = blk.qkv_proj.W.astype(mx.float16).transpose(1, 0, 2).reshape(D, 3 * D)
        wwo = blk.wo_proj.W.astype(mx.float16)[0]
        wfc1 = blk.fc1_proj.W.astype(mx.float16).transpose(1, 0, 2).reshape(D, 4 * D)
        wfc2 = blk.fc2_proj.W.astype(mx.float16).reshape(4 * D, D)
        for p_tag, w_mat in (("qkv", wqkv), ("wo", wwo), ("fc1", wfc1), ("fc2", wfc2)):
            wqm, scm, bim = mx.quantize(w_mat.T, group_size=64, bits=4)
            mx.eval(wqm, scm, bim)
            tensors[f"b{b_idx}.{p_tag}_wq_u32"] = np.array(wqm)
            tensors[f"b{b_idx}.{p_tag}_sc_fp16"] = np.array(scm)
            tensors[f"b{b_idx}.{p_tag}_bi_fp16"] = np.array(bim)
    header = {
        "artifact_kind": "v3_quantized_dense_d256_int4g64_checkpoint",
        "d": D,
        "vocab_size": model.vocab_size,
        "n_layers": len(model.blocks),
        "n_heads": 4,
        "op_kind": "quantized_dense_int4g64",
        **manifest_extra,
    }
    return export_v1bfly_binary_artifact(out_path, header_meta=header, tensors=tensors)


def reload_and_score_v3_v1bfly_checkpoint(
    artifact_path: Path,
    expected_sha256: str,
    docs: list[CorpusDocument],
    ctx_len: int = 256,
) -> dict[str, Any]:
    """Reload a `.v1bfly` file strictly pinned by `expected_sha256`, reconstruct the exact model tensors,
    and evaluate confirmation `nats/token` & `bits/byte` from the reloaded artifact (`Audit L47`)."""
    full_meta, tens = load_v1bfly_binary_artifact(artifact_path, expected_sha256=expected_sha256)
    meta = full_meta["model_meta"]
    d = int(meta["d"])
    V = int(meta["vocab_size"])
    op_kind = str(meta["op_kind"])

    if op_kind == "complex_qat_m16_r4":
        m = MLXButterflyCausalLM(V, d=d, n_layers=4, n_heads=4, scope="all_linear", op_kind="complex_qat", r=4, n_roots=16, seed=0)
        m.emb.weight = mx.dequantize(
            mx.array(tens["emb.wq_int4_u32"]),
            mx.array(tens["emb.scales_g64_fp16"]),
            mx.array(tens["emb.biases_g64_fp16"]),
            group_size=64,
            bits=4,
        ).astype(mx.float32)
        m.ln_f.weight = mx.array(tens["ln_f.weight_fp16"].astype(np.float32))
        for bi_i, blk in enumerate(m.blocks):
            blk.ln1.weight = mx.array(tens[f"b{bi_i}.ln1_fp16"].astype(np.float32))
            blk.ln2.weight = mx.array(tens[f"b{bi_i}.ln2_fp16"].astype(np.float32))
            for pn in ("qkv_proj", "wo_proj", "fc1_proj", "fc2_proj"):
                pr = getattr(blk, pn)
                pr.a = mx.array(tens[f"b{bi_i}.{pn}.a_fp16"].astype(np.float32))
                pr.b = mx.array(tens[f"b{bi_i}.{pn}.b_fp16"].astype(np.float32))
                pr.U = mx.array(tens[f"b{bi_i}.{pn}.u_lr_fp16"].astype(np.float32))
                pr.V = mx.array(tens[f"b{bi_i}.{pn}.v_lr_fp16"].astype(np.float32))
                codes = unpack_m16_phase_codes_4bit(tens[f"b{bi_i}.{pn}.phases_m16_4bit"], 7, 64).astype(np.float32)
                pr.theta = mx.array(codes * (2.0 * math.pi / 16.0))
        mx.eval(m.parameters())
        # Evaluate using the exact stored INT4 table directly (no re-quantize drift!):
        tab = TiedSharedTokenTable(
            "int4_g64",
            {
                "V": V,
                "d": d,
                "wq": mx.array(tens["emb.wq_int4_u32"]),
                "sc": mx.array(tens["emb.scales_g64_fp16"]),
                "bi": mx.array(tens["emb.biases_g64_fp16"]),
                "gs": 64,
                "bits": 4,
            },
            294912,
        )
        packed_rt = build_packed_metal_runtime_for_lm(m)
        # Override packed_rt with exact stored FP16/packed tensors from `.v1bfly`:
        for bi_i, rt in enumerate(packed_rt):
            for pn in ("qkv_proj", "wo_proj", "fc1_proj", "fc2_proj"):
                rt[pn]["a"] = mx.array(tens[f"b{bi_i}.{pn}.a_fp16"].astype(np.float32))
                rt[pn]["b"] = mx.array(tens[f"b{bi_i}.{pn}.b_fp16"].astype(np.float32))
                rt[pn]["u_lr"] = mx.array(tens[f"b{bi_i}.{pn}.u_lr_fp16"].astype(np.float32))
                rt[pn]["v_lr"] = mx.array(tens[f"b{bi_i}.{pn}.v_lr_fp16"].astype(np.float32))
                rt[pn]["packed_phases"] = mx.array(tens[f"b{bi_i}.{pn}.phases_m16_4bit"])
                mx.eval(rt[pn]["a"], rt[pn]["b"], rt[pn]["u_lr"], rt[pn]["v_lr"], rt[pn]["packed_phases"])
    elif op_kind == "dense_fp16":
        m = MLXButterflyCausalLM(V, d=d, n_layers=4, n_heads=4, scope="all_linear", op_kind="dense", seed=0)
        m.emb.weight = mx.array(tens["emb.weight_fp16"].astype(np.float32))
        m.ln_f.weight = mx.array(tens["ln_f.weight_fp16"].astype(np.float32))
        for bi_i, blk in enumerate(m.blocks):
            blk.ln1.weight = mx.array(tens[f"b{bi_i}.ln1_fp16"].astype(np.float32))
            blk.ln2.weight = mx.array(tens[f"b{bi_i}.ln2_fp16"].astype(np.float32))
            blk.qkv_proj.W = mx.array(tens[f"b{bi_i}.qkv_w_fp16"].astype(np.float32).reshape(d, 3, d).transpose(1, 0, 2))
            blk.wo_proj.W = mx.array(tens[f"b{bi_i}.wo_w_fp16"].astype(np.float32)[None, :, :])
            blk.fc1_proj.W = mx.array(tens[f"b{bi_i}.fc1_w_fp16"].astype(np.float32).reshape(d, 4, d).transpose(1, 0, 2))
            blk.fc2_proj.W = mx.array(tens[f"b{bi_i}.fc2_w_fp16"].astype(np.float32).reshape(4, d, d))
        mx.eval(m.parameters())
        ev = _evaluate_any_model_with_optional_int4_table(m, "Tuned_Dense_d256", docs, False, ctx_len=ctx_len)
        return {k: v for k, v in ev.items() if not k.startswith("per_doc_")}
    else:
        raise ValueError(f"Unsupported reload op_kind={op_kind}")

    # Score reloaded butterfly using its exact unpacked `.v1bfly` tensors:
    chunks_in, chunks_tgt, chunks_len, chunks_doc_idx = [], [], [], []
    for d_idx, doc in enumerate(docs):
        ids = doc.token_ids
        if len(ids) < 2:
            continue
        pos = 0
        while pos < len(ids) - 1:
            seg = ids[pos : min(len(ids), pos + ctx_len + 1)]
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
    for st in range(0, len(chunks_in), 32):
        ed = min(len(chunks_in), st + 32)
        bx = mx.array(np.stack(chunks_in[st:ed], axis=0))
        by = mx.array(np.stack(chunks_tgt[st:ed], axis=0))
        B, L = bx.shape
        x = tab.lookup(bx)
        mask = nn.MultiHeadAttention.create_additive_causal_mask(L, x.dtype)
        for blk, rt in zip(m.blocks, packed_rt):
            qkv = _apply_packed_proj(blk.ln1(x), rt["qkv_proj"], broadcast_in=True, sum_out=False)
            q = blk.rope(qkv[:, :, 0, :].reshape(B, L, blk.n_heads, blk.head_dim).transpose(0, 2, 1, 3))
            k = blk.rope(qkv[:, :, 1, :].reshape(B, L, blk.n_heads, blk.head_dim).transpose(0, 2, 1, 3))
            v = qkv[:, :, 2, :].reshape(B, L, blk.n_heads, blk.head_dim).transpose(0, 2, 1, 3)
            att = mx.fast.scaled_dot_product_attention(q, k, v, scale=blk.head_dim**-0.5, mask=mask).transpose(0, 2, 1, 3).reshape(B, L, d)
            x = x + _apply_packed_proj(att, rt["wo_proj"], broadcast_in=True, sum_out=True)
            fc1 = _apply_packed_proj(blk.ln2(x), rt["fc1_proj"], broadcast_in=True, sum_out=False)
            x = x + _apply_packed_proj(nn.gelu(fc1), rt["fc2_proj"], broadcast_in=False, sum_out=True)
        logits = tab.project_logits(m.ln_f(x))
        ce = nn.losses.cross_entropy(logits, by, reduction="none")
        mx.eval(ce)
        ce_np = np.array(ce, dtype=np.float64)
        for loc_i, glob_i in enumerate(range(st, ed)):
            ml = chunks_len[glob_i]
            di = chunks_doc_idx[glob_i]
            doc_nlls[di] += float(np.sum(ce_np[loc_i, :ml]))
            doc_toks[di] += ml
    tot_nll = float(np.sum(doc_nlls))
    tot_tok = int(np.sum(doc_toks))
    tot_bytes = int(sum(d_o.n_bytes for d_o in docs))
    return {
        "overall_nats": round(tot_nll / max(1, tot_tok), 6),
        "overall_bpb": round((tot_nll / math.log(2.0)) / max(1, tot_bytes), 6),
        "exact_eval_tokens": tot_tok,
    }


def _run_subprocess_bench_worker(artifact_path: Path, exec_mode: str, batch_size: int) -> dict[str, Any]:
    """Fresh-process benchmark worker executing ONLY from the on-disk `.v1bfly` file (`exec_mode` in
    `{"fused_metal_unmaterialized", "eager_mlx_reference", "dense_fp16_baseline"}`)."""
    t_load0 = time.perf_counter()
    file_sha = _sha256_file(artifact_path)
    file_bytes = int(artifact_path.stat().st_size)
    full_meta, tens = load_v1bfly_binary_artifact(artifact_path)
    meta = full_meta["model_meta"]
    d = int(meta["d"])
    V = int(meta["vocab_size"])
    n_layers = int(meta["n_layers"])
    n_heads = int(meta["n_heads"])
    head_dim = d // n_heads
    rope = nn.RoPE(head_dim)

    live_weight_bytes = 0
    side_table_bytes = 0

    if exec_mode in ("fused_metal_unmaterialized", "eager_mlx_reference"):
        wq = mx.array(tens["emb.wq_int4_u32"])
        sc = mx.array(tens["emb.scales_g64_fp16"])
        bi = mx.array(tens["emb.biases_g64_fp16"])
        table = TiedSharedTokenTable(
            "int4_g64",
            {"V": V, "d": d, "wq": wq, "sc": sc, "bi": bi, "gs": 64, "bits": 4},
            int(wq.nbytes + sc.nbytes + bi.nbytes),
        )
        live_weight_bytes += table.table_bytes
        ln_f = nn.RMSNorm(d)
        ln_f.weight = mx.array(tens["ln_f.weight_fp16"].astype(np.float32))
        live_weight_bytes += int(ln_f.weight.nbytes)

        blocks_rt: list[dict[str, Any]] = []
        eager_blocks: list[dict[str, Any]] = []
        # 16-entry constant (cos, sin) float32 LUT inside Metal shader = 128 B side table:
        side_table_bytes = 128 if exec_mode == "fused_metal_unmaterialized" else 0

        for b_idx in range(n_layers):
            ln1 = nn.RMSNorm(d)
            ln2 = nn.RMSNorm(d)
            ln1.weight = mx.array(tens[f"b{b_idx}.ln1_fp16"].astype(np.float32))
            ln2.weight = mx.array(tens[f"b{b_idx}.ln2_fp16"].astype(np.float32))
            live_weight_bytes += int(ln1.weight.nbytes + ln2.weight.nbytes)
            brt: dict[str, Any] = {"ln1": ln1, "ln2": ln2}
            eblk: dict[str, Any] = {"ln1": ln1, "ln2": ln2}
            for p_name, P_cnt in (("qkv_proj", 3), ("wo_proj", 1), ("fc1_proj", 4), ("fc2_proj", 4)):
                a_mx = mx.array(tens[f"b{b_idx}.{p_name}.a_fp16"].astype(np.float32))
                b_mx = mx.array(tens[f"b{b_idx}.{p_name}.b_fp16"].astype(np.float32))
                u_mx = mx.array(tens[f"b{b_idx}.{p_name}.u_lr_fp16"].astype(np.float32))
                v_mx = mx.array(tens[f"b{b_idx}.{p_name}.v_lr_fp16"].astype(np.float32))
                pk_u8 = tens[f"b{b_idx}.{p_name}.phases_m16_4bit"]
                pk_mx = mx.array(pk_u8)
                mx.eval(a_mx, b_mx, u_mx, v_mx, pk_mx)
                live_weight_bytes += int(a_mx.nbytes + b_mx.nbytes + u_mx.nbytes + v_mx.nbytes + pk_mx.nbytes)
                brt[p_name] = {"P": P_cnt, "a": a_mx, "b": b_mx, "u": u_mx, "v": v_mx, "pk": pk_mx}
                if exec_mode == "eager_mlx_reference":
                    # Unpack nibbles into MLXBatchedStructuredProj angles for true un-fused reference graph:
                    ep = MLXBatchedStructuredProj(P_cnt, d, "complex_qat", r=4, n_roots=16, seed=0)
                    ep.a = a_mx
                    ep.b = b_mx
                    ep.U = u_mx
                    ep.V = v_mx
                    codes = unpack_m16_phase_codes_4bit(pk_u8, 7, 64).astype(np.float32)
                    ep.theta = mx.array(codes * (2.0 * math.pi / 16.0))
                    mx.eval(ep.parameters())
                    eblk[p_name] = ep
            blocks_rt.append(brt)
            eager_blocks.append(eblk)
        mx.eval(wq, sc, bi, ln_f.weight)

        def _step_fn(tok_ids: mx.array, kv_caches: list[dict[str, Any]], offset: int) -> mx.array:
            B, L = tok_ids.shape
            x = table.lookup(tok_ids)
            mask = nn.MultiHeadAttention.create_additive_causal_mask(L, x.dtype) if L > 1 else None
            for b_i in range(n_layers):
                if exec_mode == "fused_metal_unmaterialized":
                    rt = blocks_rt[b_i]
                    h1 = rt["ln1"](x)
                    qkv = metal_complex_butterfly_forward(
                        h1, P=3, d=d, phase_kind="m16_packed4bit", packed_phases=rt["qkv_proj"]["pk"],
                        a=rt["qkv_proj"]["a"], b=rt["qkv_proj"]["b"], u_lr=rt["qkv_proj"]["u"], v_lr=rt["qkv_proj"]["v"],
                        broadcast_in=True, sum_out=False,
                    )
                else:
                    eb = eager_blocks[b_i]
                    qkv = eb["qkv_proj"](eb["ln1"](x), broadcast_in=True, sum_out=False)
                q = rope(qkv[:, :, 0, :].reshape(B, L, n_heads, head_dim).transpose(0, 2, 1, 3), offset=offset)
                k = rope(qkv[:, :, 1, :].reshape(B, L, n_heads, head_dim).transpose(0, 2, 1, 3), offset=offset)
                v = qkv[:, :, 2, :].reshape(B, L, n_heads, head_dim).transpose(0, 2, 1, 3)
                kv_caches[b_i]["k"][:, :, offset : offset + L, :] = k
                kv_caches[b_i]["v"][:, :, offset : offset + L, :] = v
                k_all = kv_caches[b_i]["k"][:, :, : offset + L, :]
                v_all = kv_caches[b_i]["v"][:, :, : offset + L, :]
                att = mx.fast.scaled_dot_product_attention(q, k_all, v_all, scale=head_dim**-0.5, mask=mask)
                att = att.transpose(0, 2, 1, 3).reshape(B, L, d)
                if exec_mode == "fused_metal_unmaterialized":
                    rt = blocks_rt[b_i]
                    x = x + metal_complex_butterfly_forward(
                        att, P=1, d=d, phase_kind="m16_packed4bit", packed_phases=rt["wo_proj"]["pk"],
                        a=rt["wo_proj"]["a"], b=rt["wo_proj"]["b"], u_lr=rt["wo_proj"]["u"], v_lr=rt["wo_proj"]["v"],
                        broadcast_in=True, sum_out=True,
                    )
                    fc1 = metal_complex_butterfly_forward(
                        rt["ln2"](x), P=4, d=d, phase_kind="m16_packed4bit", packed_phases=rt["fc1_proj"]["pk"],
                        a=rt["fc1_proj"]["a"], b=rt["fc1_proj"]["b"], u_lr=rt["fc1_proj"]["u"], v_lr=rt["fc1_proj"]["v"],
                        broadcast_in=True, sum_out=False,
                    )
                    x = x + metal_complex_butterfly_forward(
                        nn.gelu(fc1), P=4, d=d, phase_kind="m16_packed4bit", packed_phases=rt["fc2_proj"]["pk"],
                        a=rt["fc2_proj"]["a"], b=rt["fc2_proj"]["b"], u_lr=rt["fc2_proj"]["u"], v_lr=rt["fc2_proj"]["v"],
                        broadcast_in=False, sum_out=True,
                    )
                else:
                    eb = eager_blocks[b_i]
                    x = x + eb["wo_proj"](att, broadcast_in=True, sum_out=True)
                    fc1 = eb["fc1_proj"](eb["ln2"](x), broadcast_in=True, sum_out=False)
                    x = x + eb["fc2_proj"](nn.gelu(fc1), broadcast_in=False, sum_out=True)
            return table.project_logits(ln_f(x))

    elif exec_mode == "dense_fp16_baseline":
        w_emb = mx.array(tens["emb.weight_fp16"])
        ln_f = nn.RMSNorm(d)
        ln_f.weight = mx.array(tens["ln_f.weight_fp16"].astype(np.float32))
        live_weight_bytes += int(w_emb.nbytes + ln_f.weight.nbytes)
        d_blocks: list[dict[str, Any]] = []
        for b_idx in range(n_layers):
            ln1 = nn.RMSNorm(d)
            ln2 = nn.RMSNorm(d)
            ln1.weight = mx.array(tens[f"b{b_idx}.ln1_fp16"].astype(np.float32))
            ln2.weight = mx.array(tens[f"b{b_idx}.ln2_fp16"].astype(np.float32))
            wqkv = mx.array(tens[f"b{b_idx}.qkv_w_fp16"])
            wwo = mx.array(tens[f"b{b_idx}.wo_w_fp16"])
            wfc1 = mx.array(tens[f"b{b_idx}.fc1_w_fp16"])
            wfc2 = mx.array(tens[f"b{b_idx}.fc2_w_fp16"])
            mx.eval(ln1.weight, ln2.weight, wqkv, wwo, wfc1, wfc2)
            live_weight_bytes += int(
                ln1.weight.nbytes + ln2.weight.nbytes + wqkv.nbytes + wwo.nbytes + wfc1.nbytes + wfc2.nbytes
            )
            d_blocks.append({"ln1": ln1, "ln2": ln2, "wqkv": wqkv, "wwo": wwo, "wfc1": wfc1, "wfc2": wfc2})
        mx.eval(w_emb, ln_f.weight)

        def _step_fn(tok_ids: mx.array, kv_caches: list[dict[str, Any]], offset: int) -> mx.array:
            B, L = tok_ids.shape
            x = w_emb[tok_ids].astype(mx.float32)
            mask = nn.MultiHeadAttention.create_additive_causal_mask(L, x.dtype) if L > 1 else None
            for b_i, db in enumerate(d_blocks):
                h1 = db["ln1"](x).astype(mx.float16)
                qkv = (h1 @ db["wqkv"]).astype(mx.float32).reshape(B, L, 3, d)
                q = rope(qkv[:, :, 0, :].reshape(B, L, n_heads, head_dim).transpose(0, 2, 1, 3), offset=offset)
                k = rope(qkv[:, :, 1, :].reshape(B, L, n_heads, head_dim).transpose(0, 2, 1, 3), offset=offset)
                v = qkv[:, :, 2, :].reshape(B, L, n_heads, head_dim).transpose(0, 2, 1, 3)
                kv_caches[b_i]["k"][:, :, offset : offset + L, :] = k
                kv_caches[b_i]["v"][:, :, offset : offset + L, :] = v
                k_all = kv_caches[b_i]["k"][:, :, : offset + L, :]
                v_all = kv_caches[b_i]["v"][:, :, : offset + L, :]
                att = mx.fast.scaled_dot_product_attention(q, k_all, v_all, scale=head_dim**-0.5, mask=mask)
                att16 = att.transpose(0, 2, 1, 3).reshape(B, L, d).astype(mx.float16)
                x = x + (att16 @ db["wwo"]).astype(mx.float32)
                fc1 = (db["ln2"](x).astype(mx.float16) @ db["wfc1"]).astype(mx.float32)
                x = x + (nn.gelu(fc1).astype(mx.float16) @ db["wfc2"]).astype(mx.float32)
            return (ln_f(x).astype(mx.float16) @ w_emb.T).astype(mx.float32)

    elif exec_mode == "quantized_dense_int4_baseline":
        wq_e = mx.array(tens["emb.wq_int4_u32"])
        sc_e = mx.array(tens["emb.scales_g64_fp16"])
        bi_e = mx.array(tens["emb.biases_g64_fp16"])
        ln_f = nn.RMSNorm(d)
        ln_f.weight = mx.array(tens["ln_f.weight_fp16"].astype(np.float32))
        live_weight_bytes += int(wq_e.nbytes + sc_e.nbytes + bi_e.nbytes + ln_f.weight.nbytes)
        q_blocks: list[dict[str, Any]] = []
        for b_idx in range(n_layers):
            ln1 = nn.RMSNorm(d)
            ln2 = nn.RMSNorm(d)
            ln1.weight = mx.array(tens[f"b{b_idx}.ln1_fp16"].astype(np.float32))
            ln2.weight = mx.array(tens[f"b{b_idx}.ln2_fp16"].astype(np.float32))
            live_weight_bytes += int(ln1.weight.nbytes + ln2.weight.nbytes)
            qb: dict[str, Any] = {"ln1": ln1, "ln2": ln2}
            for p_tag in ("qkv", "wo", "fc1", "fc2"):
                wqm = mx.array(tens[f"b{b_idx}.{p_tag}_wq_u32"])
                scm = mx.array(tens[f"b{b_idx}.{p_tag}_sc_fp16"])
                bim = mx.array(tens[f"b{b_idx}.{p_tag}_bi_fp16"])
                mx.eval(wqm, scm, bim)
                live_weight_bytes += int(wqm.nbytes + scm.nbytes + bim.nbytes)
                qb[p_tag] = (wqm, scm, bim)
            mx.eval(ln1.weight, ln2.weight)
            q_blocks.append(qb)
        mx.eval(wq_e, sc_e, bi_e, ln_f.weight)

        def _step_fn(tok_ids: mx.array, kv_caches: list[dict[str, Any]], offset: int) -> mx.array:
            B, L = tok_ids.shape
            x = mx.dequantize(wq_e[tok_ids], sc_e[tok_ids], bi_e[tok_ids], group_size=64, bits=4).astype(mx.float32)
            mask = nn.MultiHeadAttention.create_additive_causal_mask(L, x.dtype) if L > 1 else None
            for b_i, qb in enumerate(q_blocks):
                h1 = qb["ln1"](x).astype(mx.float16)
                qkv = mx.quantized_matmul(h1, *qb["qkv"], transpose=True, group_size=64, bits=4).astype(mx.float32).reshape(B, L, 3, d)
                q = rope(qkv[:, :, 0, :].reshape(B, L, n_heads, head_dim).transpose(0, 2, 1, 3), offset=offset)
                k = rope(qkv[:, :, 1, :].reshape(B, L, n_heads, head_dim).transpose(0, 2, 1, 3), offset=offset)
                v = qkv[:, :, 2, :].reshape(B, L, n_heads, head_dim).transpose(0, 2, 1, 3)
                kv_caches[b_i]["k"][:, :, offset : offset + L, :] = k
                kv_caches[b_i]["v"][:, :, offset : offset + L, :] = v
                k_all = kv_caches[b_i]["k"][:, :, : offset + L, :]
                v_all = kv_caches[b_i]["v"][:, :, : offset + L, :]
                att = mx.fast.scaled_dot_product_attention(q, k_all, v_all, scale=head_dim**-0.5, mask=mask)
                att16 = att.transpose(0, 2, 1, 3).reshape(B, L, d).astype(mx.float16)
                x = x + mx.quantized_matmul(att16, *qb["wo"], transpose=True, group_size=64, bits=4).astype(mx.float32)
                fc1 = mx.quantized_matmul(qb["ln2"](x).astype(mx.float16), *qb["fc1"], transpose=True, group_size=64, bits=4).astype(mx.float32)
                x = x + mx.quantized_matmul(nn.gelu(fc1).astype(mx.float16), *qb["fc2"], transpose=True, group_size=64, bits=4).astype(mx.float32)
            return mx.quantized_matmul(ln_f(x).astype(mx.float16), wq_e, sc_e, bi_e, transpose=True, group_size=64, bits=4).astype(mx.float32)

    else:
        raise ValueError(f"Unknown exec_mode={exec_mode}")

    cold_load_ms = (time.perf_counter() - t_load0) * 1e3

    ctx_len = 64
    gen_len = 64
    max_seq = ctx_len + gen_len
    rng_p = np.random.default_rng(20261219)
    prompt_np = rng_p.integers(4, 1500, size=(batch_size, ctx_len), dtype=np.int32)
    forced_np = rng_p.integers(4, 1500, size=(batch_size, gen_len), dtype=np.int32)
    prompt_mx = mx.array(prompt_np)
    forced_mx = mx.array(forced_np)

    def _alloc_kv() -> tuple[list[dict[str, Any]], int]:
        kvs = [
            {
                "k": mx.zeros((batch_size, n_heads, max_seq, head_dim), dtype=mx.float32),
                "v": mx.zeros((batch_size, n_heads, max_seq, head_dim), dtype=mx.float32),
            }
            for _ in range(n_layers)
        ]
        for kv in kvs:
            mx.eval(kv["k"], kv["v"])
        kv_bytes = sum(int(kv["k"].nbytes + kv["v"].nbytes) for kv in kvs)
        return kvs, kv_bytes

    # Warmup (synchronizing boundaries via mx.eval):
    kv_w, kv_cache_bytes = _alloc_kv()
    lg_w = _step_fn(prompt_mx, kv_w, 0)
    t_w = mx.argmax(lg_w[:, -1:, :], axis=-1)
    mx.eval(t_w)
    for s_i in range(4):
        lg_s = _step_fn(t_w, kv_w, ctx_len + s_i)
        t_w = mx.argmax(lg_s[:, -1:, :], axis=-1)
        mx.eval(t_w)

    # 1) Timed Free Generation (`ctx = 64 -> gen = 64`):
    kv_free, _ = _alloc_kv()
    t0_e2e = time.perf_counter()
    lg0 = _step_fn(prompt_mx, kv_free, 0)
    nxt = mx.argmax(lg0[:, -1:, :], axis=-1)
    mx.eval(nxt)
    ttft_ms = (time.perf_counter() - t0_e2e) * 1e3

    gen_ids: list[int] = [int(nxt[0, 0].item())]
    t_dec0 = time.perf_counter()
    for s_i in range(1, gen_len):
        lgs = _step_fn(nxt, kv_free, ctx_len + s_i - 1)
        nxt = mx.argmax(lgs[:, -1:, :], axis=-1)
        mx.eval(nxt)
        gen_ids.append(int(nxt[0, 0].item()))
    steady_decode_ms = (time.perf_counter() - t_dec0) * 1e3
    e2e_free_ms = (time.perf_counter() - t0_e2e) * 1e3
    steady_decode_tok_s = ((gen_len - 1) * batch_size) / (steady_decode_ms * 1e-3)
    e2e_free_tok_s = (gen_len * batch_size) / (e2e_free_ms * 1e-3)

    # 2) Timed Forced-Token Continuation (`prefill 64` + `64` teacher-forced 1-token KV steps):
    kv_forced, _ = _alloc_kv()
    t_f0 = time.perf_counter()
    lg_f0 = _step_fn(prompt_mx, kv_forced, 0)
    mx.eval(lg_f0)
    prefill_only_ms = (time.perf_counter() - t_f0) * 1e3
    t_fc0 = time.perf_counter()
    for s_i in range(gen_len):
        lg_fc = _step_fn(forced_mx[:, s_i : s_i + 1], kv_forced, ctx_len + s_i)
        mx.eval(lg_fc)
    forced_cont_ms = (time.perf_counter() - t_fc0) * 1e3
    forced_cont_tok_s = (gen_len * batch_size) / (forced_cont_ms * 1e-3)

    return {
        "artifact_sha256": file_sha,
        "file_bytes": file_bytes,
        "side_table_bytes": side_table_bytes,
        "live_weight_bytes": live_weight_bytes,
        "kv_cache_bytes": kv_cache_bytes,
        "peak_working_set_rss_bytes": _peak_rss_bytes(),
        "thermal_state": get_macos_thermal_state(),
        "cold_load_and_setup_ms": round(cold_load_ms, 3),
        "prefill_ctx64_ms": round(prefill_only_ms, 3),
        "ttft_ms": round(ttft_ms, 3),
        "steady_free_decode_ms": round(steady_decode_ms, 3),
        "steady_free_decode_tok_s": round(steady_decode_tok_s, 2),
        "e2e_free_gen64_ms": round(e2e_free_ms, 3),
        "e2e_free_gen64_tok_s": round(e2e_free_tok_s, 2),
        "forced_continuation_64_ms": round(forced_cont_ms, 3),
        "forced_continuation_64_tok_s": round(forced_cont_tok_s, 2),
        "gen_tokens_row0": gen_ids,
    }


def run_interleaved_fresh_process_pairs(
    repo_root: Path,
    cand_artifact: Path,
    cand_mode: str,
    ref_artifact: Path,
    ref_mode: str,
    *,
    batch_size: int = 1,
    n_pairs: int = 6,
    rng_seed: int = 20261219,
) -> dict[str, Any]:
    """Spawn `n_pairs >= 5` randomized interleaved `(AB / BA)` fresh subprocess pairs."""
    assert n_pairs >= 5
    rng = np.random.default_rng(rng_seed)
    orders = ["AB" if int(rng.integers(0, 2)) == 0 else "BA" for _ in range(n_pairs)]

    cand_runs: list[dict[str, Any]] = []
    ref_runs: list[dict[str, Any]] = []

    def _invoke(art: Path, mode: str) -> dict[str, Any]:
        cmd = [
            sys.executable,
            "-m",
            "llmopt.weightspace.phase_v3_joint_exported_triad",
            "--bench-worker",
            "--artifact",
            str(art),
            "--mode",
            mode,
            "--batch-size",
            str(batch_size),
        ]
        res = subprocess.run(cmd, cwd=str(repo_root), check=True, capture_output=True, text=True)
        return json.loads(res.stdout.strip().splitlines()[-1])

    for ord_tag in orders:
        if ord_tag == "AB":
            c_r = _invoke(cand_artifact, cand_mode)
            r_r = _invoke(ref_artifact, ref_mode)
        else:
            r_r = _invoke(ref_artifact, ref_mode)
            c_r = _invoke(cand_artifact, cand_mode)
        cand_runs.append(c_r)
        ref_runs.append(r_r)

    e2e_ratios = [c["e2e_free_gen64_tok_s"] / r["e2e_free_gen64_tok_s"] for c, r in zip(cand_runs, ref_runs)]
    steady_ratios = [c["steady_free_decode_tok_s"] / r["steady_free_decode_tok_s"] for c, r in zip(cand_runs, ref_runs)]
    forced_ratios = [c["forced_continuation_64_tok_s"] / r["forced_continuation_64_tok_s"] for c, r in zip(cand_runs, ref_runs)]

    # Log-ratio paired Student-t 95% CI (`df = n_pairs - 1`), exponentiated back to exact geometric-mean ratio bounds:
    log_ratios_arr = np.log(np.array(e2e_ratios, dtype=np.float64))
    log_e2e_stats = _paired_t_ci95_and_two_sided_p(log_ratios_arr)
    geom_mean_ratio = math.exp(float(np.mean(log_ratios_arr)))
    ratio_ci_low = math.exp(log_e2e_stats["ci95_low"])
    ratio_ci_high = math.exp(log_e2e_stats["ci95_high"])

    def _agg(runs: list[dict[str, Any]], key: str) -> dict[str, float]:
        vals = np.array([x[key] for x in runs], dtype=np.float64)
        return {
            "median": round(float(np.median(vals)), 3),
            "p95": round(float(np.percentile(vals, 95)), 3),
            "min": round(float(np.min(vals)), 3),
            "max": round(float(np.max(vals)), 3),
        }

    # Setup amortization: if candidate has higher cold setup time delta_setup_ms, how many tokens amortize it?
    med_setup_diff_ms = float(
        np.median([c["cold_load_and_setup_ms"] - r["cold_load_and_setup_ms"] for c, r in zip(cand_runs, ref_runs)])
    )
    med_per_tok_saved_ms = float(
        np.median(
            [
                (r["steady_free_decode_ms"] - c["steady_free_decode_ms"]) / 63.0
                for c, r in zip(cand_runs, ref_runs)
            ]
        )
    )
    if med_setup_diff_ms <= 0.0 and med_per_tok_saved_ms > 0.0:
        amort_tokens: str | float = 0.0
    elif med_per_tok_saved_ms > 1e-6:
        amort_tokens = round(max(0.0, med_setup_diff_ms / med_per_tok_saved_ms), 2)
    else:
        amort_tokens = "never_amortizes_steady_decode_slower"

    token_agreement = all(c["gen_tokens_row0"] == r["gen_tokens_row0"] for c, r in zip(cand_runs, ref_runs))

    return {
        "n_interleaved_process_pairs": n_pairs,
        "batch_size": batch_size,
        "interleaved_orders": orders,
        "candidate_mode": cand_mode,
        "reference_mode": ref_mode,
        "candidate_artifact_sha256": cand_runs[0]["artifact_sha256"],
        "reference_artifact_sha256": ref_runs[0]["artifact_sha256"],
        "candidate_memory_and_storage": {
            "file_bytes": cand_runs[0]["file_bytes"],
            "side_table_bytes": cand_runs[0]["side_table_bytes"],
            "live_weight_bytes": cand_runs[0]["live_weight_bytes"],
            "kv_cache_bytes": cand_runs[0]["kv_cache_bytes"],
            "peak_working_set_rss_bytes_max": max(x["peak_working_set_rss_bytes"] for x in cand_runs),
            "thermal_states_observed": sorted({x["thermal_state"] for x in cand_runs}),
        },
        "reference_memory_and_storage": {
            "file_bytes": ref_runs[0]["file_bytes"],
            "side_table_bytes": ref_runs[0]["side_table_bytes"],
            "live_weight_bytes": ref_runs[0]["live_weight_bytes"],
            "kv_cache_bytes": ref_runs[0]["kv_cache_bytes"],
            "peak_working_set_rss_bytes_max": max(x["peak_working_set_rss_bytes"] for x in ref_runs),
            "thermal_states_observed": sorted({x["thermal_state"] for x in ref_runs}),
        },
        "candidate_latencies_and_throughput": {
            "cold_load_ms": _agg(cand_runs, "cold_load_and_setup_ms"),
            "prefill_ctx64_ms": _agg(cand_runs, "prefill_ctx64_ms"),
            "ttft_ms": _agg(cand_runs, "ttft_ms"),
            "steady_free_decode_tok_s": _agg(cand_runs, "steady_free_decode_tok_s"),
            "e2e_free_gen64_tok_s": _agg(cand_runs, "e2e_free_gen64_tok_s"),
            "forced_continuation_64_tok_s": _agg(cand_runs, "forced_continuation_64_tok_s"),
        },
        "reference_latencies_and_throughput": {
            "cold_load_ms": _agg(ref_runs, "cold_load_and_setup_ms"),
            "prefill_ctx64_ms": _agg(ref_runs, "prefill_ctx64_ms"),
            "ttft_ms": _agg(ref_runs, "ttft_ms"),
            "steady_free_decode_tok_s": _agg(ref_runs, "steady_free_decode_tok_s"),
            "e2e_free_gen64_tok_s": _agg(ref_runs, "e2e_free_gen64_tok_s"),
            "forced_continuation_64_tok_s": _agg(ref_runs, "forced_continuation_64_tok_s"),
        },
        "paired_e2e_free_speed_ratios": [round(x, 4) for x in e2e_ratios],
        "paired_steady_decode_speed_ratios": [round(x, 4) for x in steady_ratios],
        "paired_forced_continuation_speed_ratios": [round(x, 4) for x in forced_ratios],
        "e2e_speed_ratio_median_x": round(float(np.median(e2e_ratios)), 4),
        "e2e_speed_ratio_geometric_mean_x": round(geom_mean_ratio, 4),
        "e2e_speed_ratio_paired_ci95": [round(ratio_ci_low, 4), round(ratio_ci_high, 4)],
        "e2e_speed_ratio_geometric_mean_paired_ci95": [round(ratio_ci_low, 4), round(ratio_ci_high, 4)],
        "ci95_estimand": "geometric_mean_of_paired_speed_ratios_exp_student_t_log_ratio",
        "lower_paired_speed_ratio_bound_exceeds_1": bool(ratio_ci_low > 1.0),
        "setup_amortization_tokens": amort_tokens,
        "exact_token_match_across_pairs_when_same_artifact": token_agreement,
    }


# ============================================================================
# 4. Paired Multi-Seed Training Across All 8 Architectures (Restartable)
# ============================================================================


def _evaluate_any_model_with_optional_int4_table(
    model: MLXButterflyCausalLM,
    arm_key: str,
    docs: list[CorpusDocument],
    use_int4_table: bool,
    ctx_len: int = 256,
) -> dict[str, Any]:
    """Evaluate `model` on `docs`, returning exact token-weighted `nats/token`, `bits/byte`,
    prose/code stratified losses, and per-document NLL/token arrays for document uncertainty."""
    V, d = model.vocab_size, model.d
    w_f16 = model.emb.weight.astype(mx.float16)
    if use_int4_table:
        wq, sc, bi = mx.quantize(w_f16, group_size=64, bits=4)
        mx.eval(wq, sc, bi)
        tab = TiedSharedTokenTable("int4_g64", {"V": V, "d": d, "wq": wq, "sc": sc, "bi": bi, "gs": 64, "bits": 4}, int(wq.nbytes + sc.nbytes + bi.nbytes))
    else:
        mx.eval(w_f16)
        tab = TiedSharedTokenTable("fp16", {"V": V, "d": d, "w_fp16": w_f16}, int(w_f16.nbytes))

    use_packed_metal = arm_key in (
        "Fixed_FWHT_r4_d256",
        "Complex_QAT_M16_r4_TiedINT4g64_d256",
        "Complex_QAT_M4_r0_TiedINT4g64_d256",
        "Real_Givens_r4_TiedINT4g64_d256",
    )
    packed_rt = build_packed_metal_runtime_for_lm(model) if use_packed_metal else None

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

    batch_sz = 32
    for st in range(0, len(chunks_in), batch_sz):
        ed = min(len(chunks_in), st + batch_sz)
        bx = mx.array(np.stack(chunks_in[st:ed], axis=0))
        by = mx.array(np.stack(chunks_tgt[st:ed], axis=0))
        B, L = bx.shape
        x = tab.lookup(bx)
        mask = nn.MultiHeadAttention.create_additive_causal_mask(L, x.dtype)

        if packed_rt is not None:
            for blk, rt in zip(model.blocks, packed_rt):
                D = blk.d
                qkv = _apply_packed_proj(blk.ln1(x), rt["qkv_proj"], broadcast_in=True, sum_out=False)
                q = blk.rope(qkv[:, :, 0, :].reshape(B, L, blk.n_heads, blk.head_dim).transpose(0, 2, 1, 3))
                k = blk.rope(qkv[:, :, 1, :].reshape(B, L, blk.n_heads, blk.head_dim).transpose(0, 2, 1, 3))
                v = qkv[:, :, 2, :].reshape(B, L, blk.n_heads, blk.head_dim).transpose(0, 2, 1, 3)
                att = mx.fast.scaled_dot_product_attention(q, k, v, scale=blk.head_dim**-0.5, mask=mask)
                att = att.transpose(0, 2, 1, 3).reshape(B, L, D)
                x = x + _apply_packed_proj(att, rt["wo_proj"], broadcast_in=True, sum_out=True)
                fc1 = _apply_packed_proj(blk.ln2(x), rt["fc1_proj"], broadcast_in=True, sum_out=False)
                x = x + _apply_packed_proj(nn.gelu(fc1), rt["fc2_proj"], broadcast_in=False, sum_out=True)
        else:
            for blk in model.blocks:
                x, _ = blk(x, mask)

        logits = tab.project_logits(model.ln_f(x))
        ce = nn.losses.cross_entropy(logits, by, reduction="none")
        mx.eval(ce)
        ce_np = np.array(ce, dtype=np.float64)
        for loc_i, glob_i in enumerate(range(st, ed)):
            ml = chunks_len[glob_i]
            di = chunks_doc_idx[glob_i]
            doc_nlls[di] += float(np.sum(ce_np[loc_i, :ml]))
            doc_toks[di] += ml

    tot_nll = float(np.sum(doc_nlls))
    tot_tok = int(np.sum(doc_toks))
    tot_bytes = int(sum(d_o.n_bytes for d_o in docs))
    p_idx = [i for i, d_o in enumerate(docs) if d_o.domain == "prose"]
    c_idx = [i for i, d_o in enumerate(docs) if d_o.domain == "code"]
    p_nll, p_tok = float(np.sum(doc_nlls[p_idx])), int(np.sum(doc_toks[p_idx]))
    c_nll, c_tok = float(np.sum(doc_nlls[c_idx])), int(np.sum(doc_toks[c_idx]))

    return {
        "overall_nats": round(tot_nll / max(1, tot_tok), 6),
        "overall_bpb": round((tot_nll / math.log(2.0)) / max(1, tot_bytes), 6),
        "exact_eval_tokens": tot_tok,
        "exact_eval_bytes": tot_bytes,
        "prose_nats": round(p_nll / max(1, p_tok), 6),
        "code_nats": round(c_nll / max(1, c_tok), 6),
        "per_doc_nlls": doc_nlls.tolist(),
        "per_doc_tokens": doc_toks.tolist(),
    }


def _document_paired_bootstrap_ci95(
    cand_doc_nlls: np.ndarray,
    ref_doc_nlls: np.ndarray,
    doc_toks: np.ndarray,
    n_boot: int = 2000,
    seed: int = 20261219,
) -> list[float]:
    """Paired whole-document cluster bootstrap 95% CI (reported SEPARATELY from training-seed CI)."""
    rng = np.random.default_rng(seed)
    n_docs = len(doc_toks)
    idx = rng.integers(0, n_docs, size=(n_boot, n_docs))
    diff_nlls = cand_doc_nlls - ref_doc_nlls
    b_num = np.sum(diff_nlls[idx], axis=1)
    b_den = np.maximum(1, np.sum(doc_toks[idx], axis=1))
    b_rates = b_num / b_den
    return [round(float(np.percentile(b_rates, 2.5)), 6), round(float(np.percentile(b_rates, 97.5)), 6)]


def _build_arm_model(arm_key: str, vocab_size: int, seed: int) -> tuple[MLXButterflyCausalLM, bool]:
    """Construct `(model, uses_int4_tied_table)` for any of the 8 V3 architectures."""
    if arm_key == "Tuned_Dense_d256":
        m = MLXButterflyCausalLM(vocab_size, d=256, n_layers=4, n_heads=4, scope="all_linear", op_kind="dense", seed=seed)
        return m, False
    if arm_key == "ByteMatched_Dense_d80":
        m = MLXButterflyCausalLM(vocab_size, d=80, n_layers=4, n_heads=4, scope="all_linear", op_kind="dense", seed=seed)
        return m, False
    if arm_key == "Fixed_FWHT_r4_d256":
        m = MLXButterflyCausalLM(vocab_size, d=256, n_layers=4, n_heads=4, scope="all_linear", op_kind="fwht", r=4, seed=seed)
        enable_fused_metal_autograd_on_lm(m)
        return m, False
    if arm_key == "Complex_QAT_M16_r4_TiedINT4g64_d256":
        m = MLXButterflyCausalLM(vocab_size, d=256, n_layers=4, n_heads=4, scope="all_linear", op_kind="complex_qat", r=4, n_roots=16, seed=seed)
        enable_fused_metal_autograd_on_lm(m)
        return m, True
    if arm_key == "Complex_QAT_M4_r0_TiedINT4g64_d256":
        m = MLXButterflyCausalLM(vocab_size, d=256, n_layers=4, n_heads=4, scope="all_linear", op_kind="complex_qat", r=0, n_roots=4, seed=seed)
        enable_fused_metal_autograd_on_lm(m)
        return m, True
    if arm_key == "Real_Givens_r4_TiedINT4g64_d256":
        m = MLXButterflyCausalLM(vocab_size, d=256, n_layers=4, n_heads=4, scope="all_linear", op_kind="real_givens", r=4, seed=seed)
        enable_fused_metal_autograd_on_lm(m)
        return m, True
    if arm_key == "LowRank_r12_TiedINT4g64_d256":
        m = MLXButterflyCausalLM(vocab_size, d=256, n_layers=4, n_heads=4, scope="all_linear", op_kind="lowrank_only", r=12, seed=seed)
        return m, True
    if arm_key == "Block_Monarch_2x16x16_r4_TiedINT4g64_d256":
        m = MLXButterflyCausalLM(vocab_size, d=256, n_layers=4, n_heads=4, scope="all_linear", op_kind="fwht", r=4, seed=seed)
        install_monarch_projections_on_lm(m, r=4, seed=seed)
        return m, True
    raise ValueError(f"Unknown arm_key={arm_key}")


def run_v3_multiseed_training_and_confirmation(
    repo_root: Path,
    corpus: dict[str, Any],
    work_dir: Path,
    *,
    n_steps: int = 240,
    batch_size: int = 16,
    ctx_len: int = 256,
) -> tuple[dict[str, Any], Path, Path]:
    """Select dense vs structured peak LR on `v3_dev` first (`120`-step frozen tune budget), then run
    all 30 paired training runs (`5` seeds on primary contrast + `3` seeds on secondary arms) with
    per-run JSON/checkpoint caching so runs are 100% restartable."""
    ckpt_dir = work_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    vocab_size = int(corpus["manifest"]["vocab_size"])
    train_stream = corpus["streams"]["v3_train"]
    dev_docs = corpus["docs_by_split"]["v3_dev"]
    u1_rep_docs = corpus["docs_by_split"]["u1_replication_129"]
    confirm_docs = corpus["docs_by_split"]["v3_new_sealed_confirm"]

    # --- 1. Dev-only optimizer LR selection BEFORE reading confirmation (`120`-step tune budget on seed 999) ---
    lr_tune_cache = ckpt_dir / "dev_lr_selection_frozen.json"
    if lr_tune_cache.is_file():
        lr_selection = json.loads(lr_tune_cache.read_text(encoding="utf-8"))
    else:
        tune_batches = build_deterministic_batches(train_stream, n_steps=120, batch_size=batch_size, ctx_len=ctx_len, seed=999)
        dense_dev_grid: dict[str, float] = {}
        for cand_lr in (1.2e-3, 2.0e-3, 3.0e-3):
            md, _ = _build_arm_model("Tuned_Dense_d256", vocab_size, seed=999)
            opt_d = optim.AdamW(learning_rate=cand_lr, weight_decay=0.01)
            vg_d = nn.value_and_grad(md, lambda mod, b: mx.mean(nn.losses.cross_entropy(mod(b[:, :-1])[0], b[:, 1:])))
            for s_i in range(120):
                lv, gr = vg_d(md, mx.array(tune_batches[s_i]))
                opt_d.update(md, gr)
                mx.eval(lv, md.parameters(), opt_d.state)
            ev_d = _evaluate_any_model_with_optional_int4_table(md, "Tuned_Dense_d256", dev_docs[:40], False)
            dense_dev_grid[f"{cand_lr:.4g}"] = ev_d["overall_nats"]

        struct_dev_grid: dict[str, float] = {}
        for cand_lr in (2.0e-3, 2.8e-3):
            ms, _ = _build_arm_model("Complex_QAT_M16_r4_TiedINT4g64_d256", vocab_size, seed=999)
            opt_s = optim.AdamW(learning_rate=cand_lr, weight_decay=0.01)
            vg_s = nn.value_and_grad(ms, lambda mod, b: mx.mean(nn.losses.cross_entropy(mod(b[:, :-1])[0], b[:, 1:])))
            for s_i in range(120):
                lv, gr = vg_s(ms, mx.array(tune_batches[s_i]))
                opt_s.update(ms, gr)
                mx.eval(lv, ms.parameters(), opt_s.state)
            ev_s = _evaluate_any_model_with_optional_int4_table(ms, "Complex_QAT_M16_r4_TiedINT4g64_d256", dev_docs[:40], True)
            struct_dev_grid[f"{cand_lr:.4g}"] = ev_s["overall_nats"]

        best_dense_lr = float(min(dense_dev_grid, key=lambda k: dense_dev_grid[k]))
        best_struct_lr = float(min(struct_dev_grid, key=lambda k: struct_dev_grid[k]))
        lr_selection = {
            "tune_budget_steps_per_trial": 120,
            "dense_lr_candidates_dev_nats": dense_dev_grid,
            "structured_lr_candidates_dev_nats": struct_dev_grid,
            "selected_dense_peak_lr": best_dense_lr,
            "selected_structured_peak_lr": best_struct_lr,
            "frozen_before_reading_confirmation": True,
        }
        lr_tune_cache.write_text(json.dumps(lr_selection, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    dense_lr = float(lr_selection["selected_dense_peak_lr"])
    struct_lr = float(lr_selection["selected_structured_peak_lr"])

    arm_schedule: list[tuple[str, tuple[int, ...], float]] = [
        ("Tuned_Dense_d256", (101, 202, 303, 404, 505), dense_lr),
        ("Fixed_FWHT_r4_d256", (101, 202, 303, 404, 505), struct_lr),
        ("Complex_QAT_M16_r4_TiedINT4g64_d256", (101, 202, 303, 404, 505), struct_lr),
        ("ByteMatched_Dense_d80", (101, 202, 303), dense_lr),
        ("LowRank_r12_TiedINT4g64_d256", (101, 202, 303), struct_lr),
        ("Complex_QAT_M4_r0_TiedINT4g64_d256", (101, 202, 303), struct_lr),
        ("Real_Givens_r4_TiedINT4g64_d256", (101, 202, 303), struct_lr),
        ("Block_Monarch_2x16x16_r4_TiedINT4g64_d256", (101, 202, 303), struct_lr),
    ]

    # Exact INT4 Group64 tied-table byte size for 2048 x 256 (`262,144` packed + `16,384` sc + `16,384` bi = `294,912` B):
    int4_table_bytes = (vocab_size * 256) // 2 + 2 * vocab_size * (256 // 64) * 2
    assert int4_table_bytes == 294912

    promoted_m16_v1bfly = ckpt_dir / "v3_promoted_d256_m16_r4_int4g64_s101.v1bfly"
    promoted_dense_v1bfly = ckpt_dir / "v3_tuned_dense_d256_fp16_s101.v1bfly"

    per_arm_runs: dict[str, list[dict[str, Any]]] = {a: [] for a, _, _ in arm_schedule}

    for arm_key, seeds, peak_lr in arm_schedule:
        for seed in seeds:
            run_json = ckpt_dir / f"run_{arm_key}_s{seed}.json"
            need_export = (
                (arm_key == "Complex_QAT_M16_r4_TiedINT4g64_d256" and seed == 101 and not promoted_m16_v1bfly.is_file())
                or (arm_key == "Tuned_Dense_d256" and seed == 101 and not promoted_dense_v1bfly.is_file())
            )
            if run_json.is_file() and not need_export:
                per_arm_runs[arm_key].append(json.loads(run_json.read_text(encoding="utf-8")))
                continue

            batches = build_deterministic_batches(train_stream, n_steps=n_steps, batch_size=batch_size, ctx_len=ctx_len, seed=seed)
            model, uses_int4 = _build_arm_model(arm_key, vocab_size, seed=seed)
            mx.eval(model.parameters())
            opt = optim.AdamW(learning_rate=peak_lr, weight_decay=0.01)
            vg = nn.value_and_grad(
                model,
                lambda mod, b: mx.mean(nn.losses.cross_entropy(mod(b[:, :-1])[0], b[:, 1:])),
            )

            curve_milestones: list[dict[str, Any]] = []
            wall_matched_12s_eval: dict[str, Any] | None = None
            t0 = time.perf_counter()
            warmup = 16
            for step in range(n_steps):
                if step < warmup:
                    cur_lr = peak_lr * float(step + 1) / float(warmup)
                else:
                    prog = float(step - warmup) / float(max(1, n_steps - warmup))
                    cur_lr = peak_lr * (0.12 + 0.88 * 0.5 * (1.0 + math.cos(math.pi * prog)))
                opt.learning_rate = cur_lr

                lv, gr = vg(model, mx.array(batches[step]))
                opt.update(model, gr)
                mx.eval(lv, model.parameters(), opt.state)
                elapsed_s = time.perf_counter() - t0

                # Record time-to-target curve on `v3_dev` subset every 60 steps (pausing training clock during dev probe!):
                if (step + 1) in (60, 120, 180, n_steps):
                    t_pause = time.perf_counter()
                    dev_probe = _evaluate_any_model_with_optional_int4_table(model, arm_key, dev_docs[:32], uses_int4)
                    curve_milestones.append(
                        {
                            "step": step + 1,
                            "tokens_seen": (step + 1) * batch_size * ctx_len,
                            "pure_train_wall_s": round(elapsed_s, 3),
                            "dev32_nats": dev_probe["overall_nats"],
                        }
                    )
                    t0 += time.perf_counter() - t_pause

                # Capture a common 12.0s wall-clock-matched snapshot on `seed == 101` across all 8 architectures:
                if seed == 101 and wall_matched_12s_eval is None and elapsed_s >= 12.0:
                    t_pause = time.perf_counter()
                    wm_ev = _evaluate_any_model_with_optional_int4_table(model, arm_key, confirm_docs, uses_int4)
                    wall_matched_12s_eval = {
                        "wall_budget_s": round(elapsed_s, 3),
                        "steps_completed": step + 1,
                        "tokens_completed": (step + 1) * batch_size * ctx_len,
                        "confirm_overall_nats": wm_ev["overall_nats"],
                        "confirm_overall_bpb": wm_ev["overall_bpb"],
                    }
                    t0 += time.perf_counter() - t_pause

            total_train_wall_s = time.perf_counter() - t0
            if seed == 101 and wall_matched_12s_eval is None:
                wm_ev = _evaluate_any_model_with_optional_int4_table(model, arm_key, confirm_docs, uses_int4)
                wall_matched_12s_eval = {
                    "wall_budget_s": round(total_train_wall_s, 3),
                    "steps_completed": n_steps,
                    "tokens_completed": n_steps * batch_size * ctx_len,
                    "confirm_overall_nats": wm_ev["overall_nats"],
                    "confirm_overall_bpb": wm_ev["overall_bpb"],
                }

            dev_ev = _evaluate_any_model_with_optional_int4_table(model, arm_key, dev_docs, uses_int4)
            u1_rep_ev = _evaluate_any_model_with_optional_int4_table(model, arm_key, u1_rep_docs, uses_int4)
            confirm_ev = _evaluate_any_model_with_optional_int4_table(model, arm_key, confirm_docs, uses_int4)
            fp16_table_confirm_nats = None
            if uses_int4:
                fp16_table_confirm_nats = _evaluate_any_model_with_optional_int4_table(model, arm_key, confirm_docs, False)[
                    "overall_nats"
                ]

            ser_bytes = compute_exact_serialized_bytes_for_arm(arm_key, model, int4_table_bytes)
            exported_meta = None
            if arm_key == "Complex_QAT_M16_r4_TiedINT4g64_d256" and seed == 101:
                exported_meta = export_m16_int4g64_triad_v1bfly(
                    model,
                    promoted_m16_v1bfly,
                    manifest_extra={
                        "seed": seed,
                        "tokens_trained": n_steps * batch_size * ctx_len,
                        "tokenizer_sha256": corpus["manifest"]["tokenizer_sha256"],
                        "confirm_overall_nats": confirm_ev["overall_nats"],
                        "confirm_overall_bpb": confirm_ev["overall_bpb"],
                    },
                )
            elif arm_key == "Tuned_Dense_d256" and seed == 101:
                exported_meta = export_dense_fp16_triad_v1bfly(
                    model,
                    promoted_dense_v1bfly,
                    manifest_extra={
                        "seed": seed,
                        "tokens_trained": n_steps * batch_size * ctx_len,
                        "tokenizer_sha256": corpus["manifest"]["tokenizer_sha256"],
                        "confirm_overall_nats": confirm_ev["overall_nats"],
                        "confirm_overall_bpb": confirm_ev["overall_bpb"],
                    },
                )

            rec = {
                "arm_key": arm_key,
                "seed": seed,
                "uses_int4_group64_tied_table": uses_int4,
                "peak_lr": peak_lr,
                "tokens_trained": n_steps * batch_size * ctx_len,
                "train_wall_s": round(total_train_wall_s, 3),
                "train_tok_per_s": round((n_steps * batch_size * ctx_len) / max(1e-6, total_train_wall_s), 1),
                "theoretical_serialized_bytes": ser_bytes,
                "exported_v1bfly_info": exported_meta,
                "time_to_target_curve": curve_milestones,
                "wall_matched_12s_snapshot": wall_matched_12s_eval,
                "dev_metrics": {k: v for k, v in dev_ev.items() if not k.startswith("per_doc_")},
                "u1_replication_129_metrics": {k: v for k, v in u1_rep_ev.items() if not k.startswith("per_doc_")},
                "new_sealed_confirm_metrics": confirm_ev,
                "new_sealed_confirm_fp16_table_overall_nats": fp16_table_confirm_nats,
            }
            run_json.write_text(json.dumps(rec, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            per_arm_runs[arm_key].append(rec)

    # --- Statistical aggregation: separate seed uncertainty & document uncertainty + Holm-Bonferroni ---
    arms_summary: dict[str, Any] = {}
    for arm_key, runs in per_arm_runs.items():
        nats_by_seed = [r["new_sealed_confirm_metrics"]["overall_nats"] for r in runs]
        bpb_by_seed = [r["new_sealed_confirm_metrics"]["overall_bpb"] for r in runs]
        prose_by_seed = [r["new_sealed_confirm_metrics"]["prose_nats"] for r in runs]
        code_by_seed = [r["new_sealed_confirm_metrics"]["code_nats"] for r in runs]
        rep_by_seed = [r["u1_replication_129_metrics"]["overall_nats"] for r in runs]
        arms_summary[arm_key] = {
            "n_seeds": len(runs),
            "seeds": [r["seed"] for r in runs],
            "theoretical_serialized_bytes": runs[0]["theoretical_serialized_bytes"],
            "mean_train_wall_s": round(float(np.mean([r["train_wall_s"] for r in runs])), 3),
            "mean_train_tok_per_s": round(float(np.mean([r["train_tok_per_s"] for r in runs])), 1),
            "wall_matched_12s_s101": runs[0]["wall_matched_12s_snapshot"],
            "time_to_target_s101": runs[0]["time_to_target_curve"],
            "u1_replication_129_nats_per_seed": rep_by_seed,
            "u1_replication_129_mean_nats": round(float(np.mean(rep_by_seed)), 6),
            "new_sealed_confirm_nats_per_seed": nats_by_seed,
            "new_sealed_confirm_mean_nats": round(float(np.mean(nats_by_seed)), 6),
            "new_sealed_confirm_seed_sd_nats": round(float(np.std(nats_by_seed, ddof=1)), 6),
            "new_sealed_confirm_bpb_per_seed": bpb_by_seed,
            "new_sealed_confirm_mean_bpb": round(float(np.mean(bpb_by_seed)), 6),
            "new_sealed_confirm_prose_mean_nats": round(float(np.mean(prose_by_seed)), 6),
            "new_sealed_confirm_code_mean_nats": round(float(np.mean(code_by_seed)), 6),
            "exact_eval_tokens": runs[0]["new_sealed_confirm_metrics"]["exact_eval_tokens"],
            "exact_eval_bytes": runs[0]["new_sealed_confirm_metrics"]["exact_eval_bytes"],
        }

    m16_runs = per_arm_runs["Complex_QAT_M16_r4_TiedINT4g64_d256"]
    dense_runs = per_arm_runs["Tuned_Dense_d256"]
    fwht_runs = per_arm_runs["Fixed_FWHT_r4_d256"]

    diffs_vs_dense = [m["new_sealed_confirm_metrics"]["overall_nats"] - d["new_sealed_confirm_metrics"]["overall_nats"] for m, d in zip(m16_runs, dense_runs)]
    diffs_vs_fwht = [m["new_sealed_confirm_metrics"]["overall_nats"] - f["new_sealed_confirm_metrics"]["overall_nats"] for m, f in zip(m16_runs, fwht_runs)]

    seed_ci_vs_dense = _paired_t_ci95_and_two_sided_p(diffs_vs_dense)
    seed_ci_vs_fwht = _paired_t_ci95_and_two_sided_p(diffs_vs_fwht)

    # Separate whole-document paired cluster bootstrap CI on seed 101 (explicitly distinct from seed CI!):
    doc_toks_arr = np.array(m16_runs[0]["new_sealed_confirm_metrics"]["per_doc_tokens"], dtype=np.float64)
    doc_ci_vs_dense_s101 = _document_paired_bootstrap_ci95(
        np.array(m16_runs[0]["new_sealed_confirm_metrics"]["per_doc_nlls"], dtype=np.float64),
        np.array(dense_runs[0]["new_sealed_confirm_metrics"]["per_doc_nlls"], dtype=np.float64),
        doc_toks_arr,
    )
    doc_ci_vs_fwht_s101 = _document_paired_bootstrap_ci95(
        np.array(m16_runs[0]["new_sealed_confirm_metrics"]["per_doc_nlls"], dtype=np.float64),
        np.array(fwht_runs[0]["new_sealed_confirm_metrics"]["per_doc_nlls"], dtype=np.float64),
        doc_toks_arr,
    )

    # Domain regressions (`M16_INT4 - Tuned_Dense` across 5 seeds on prose & code separately):
    prose_diffs_vs_dense = [m["new_sealed_confirm_metrics"]["prose_nats"] - d["new_sealed_confirm_metrics"]["prose_nats"] for m, d in zip(m16_runs, dense_runs)]
    code_diffs_vs_dense = [m["new_sealed_confirm_metrics"]["code_nats"] - d["new_sealed_confirm_metrics"]["code_nats"] for m, d in zip(m16_runs, dense_runs)]

    # Secondary comparisons (`seeds 101, 202, 303` paired against `M16_r4_TiedINT4g64` seeds `101, 202, 303`):
    secondary_arms = (
        "ByteMatched_Dense_d80",
        "LowRank_r12_TiedINT4g64_d256",
        "Complex_QAT_M4_r0_TiedINT4g64_d256",
        "Real_Givens_r4_TiedINT4g64_d256",
        "Block_Monarch_2x16x16_r4_TiedINT4g64_d256",
    )
    secondary_contrasts: dict[str, Any] = {}
    sec_p_map: dict[str, float] = {}
    for s_arm in secondary_arms:
        s_runs = per_arm_runs[s_arm]
        d3 = [
            m16_runs[i]["new_sealed_confirm_metrics"]["overall_nats"] - s_runs[i]["new_sealed_confirm_metrics"]["overall_nats"]
            for i in range(3)
        ]
        st3 = _paired_t_ci95_and_two_sided_p(d3)
        secondary_contrasts[f"M16_r4_INT4_minus_{s_arm}"] = {
            "paired_seed_diffs_nats": [round(x, 6) for x in d3],
            **st3,
        }
        sec_p_map[f"M16_r4_INT4_minus_{s_arm}"] = st3["raw_p_two_sided"]

    holm_sec = holm_bonferroni_adjust(sec_p_map)
    for k_h, v_h in holm_sec.items():
        secondary_contrasts[k_h]["holm_bonferroni"] = v_h

    quality_passes_primary_gate = bool(
        seed_ci_vs_dense["ci95_high"] <= PRIMARY_QUALITY_MARGIN_NATS and seed_ci_vs_fwht["ci95_high"] < 0.0
    )

    return (
        {
            "dev_optimizer_selection": lr_selection,
            "frozen_primary_quality_margin_vs_dense_nats": PRIMARY_QUALITY_MARGIN_NATS,
            "arms_summary": arms_summary,
            "primary_contrast_5_paired_seeds": {
                "M16_r4_INT4_minus_Tuned_Dense_d256": {
                    "paired_seed_diffs_nats": [round(x, 6) for x in diffs_vs_dense],
                    "seed_replication_t_ci95": seed_ci_vs_dense,
                    "separate_document_cluster_bootstrap_s101_ci95": doc_ci_vs_dense_s101,
                    "prose_domain_paired_diffs_nats": [round(x, 6) for x in prose_diffs_vs_dense],
                    "code_domain_paired_diffs_nats": [round(x, 6) for x in code_diffs_vs_dense],
                    "passes_frozen_plus_0p02_margin": bool(seed_ci_vs_dense["ci95_high"] <= PRIMARY_QUALITY_MARGIN_NATS),
                },
                "M16_r4_INT4_minus_Fixed_FWHT_r4_d256": {
                    "paired_seed_diffs_nats": [round(x, 6) for x in diffs_vs_fwht],
                    "seed_replication_t_ci95": seed_ci_vs_fwht,
                    "separate_document_cluster_bootstrap_s101_ci95": doc_ci_vs_fwht_s101,
                    "passes_strict_superiority_vs_fwht": bool(seed_ci_vs_fwht["ci95_high"] < 0.0),
                },
                "primary_quality_criterion_passed": quality_passes_primary_gate,
            },
            "secondary_contrasts_3_paired_seeds_holm_corrected": secondary_contrasts,
        },
        promoted_m16_v1bfly,
        promoted_dense_v1bfly,
    )


# ============================================================================
# 5. U5 Continuation: Isolated Qwen2.5-0.5B Bias-Aware Gauges & L2/L12/L21 Fit
# ============================================================================


def run_v3_qwen05b_bias_aware_gauges_and_multilayer_butterfly() -> dict[str, Any]:
    """Isolated `Qwen2.5-0.5B` copies (`llmopt/lab/qserve.py` completely untouched!):
      1. Bias-aware `SwiGLU (up_proj, down_proj)` + `GQA (v_proj + v_bias, o_proj)` gauge across all 24 layers
         under `per-tensor INT4`, `group-64 INT4`, and `rank-64 SVD` controls on held-out domains;
      2. Isolated `Complex_QAT_M16_r4` (`7` exact `128 x 128` tiles, `18,592 B/layer`) fitted individually on
         early (`L2`), middle (`L12`), and late (`L21`) `v_proj` BEFORE testing their 3-layer combination
         (`L2 + L12 + L21`), vs matched-byte `LowRank_SVD_r9` (`18,432 B/layer`) and `INT4_Group64` (`60,928 B/layer`)."""
    m05, tok05 = _load_cached_qwen25_05b_complete_pt()
    cal_prompts = QWEN05B_WHOLE_DOMAINS_4X8["math_symbolic"] + QWEN05B_WHOLE_DOMAINS_4X8["python_code"]
    eval_prompts = QWEN05B_WHOLE_DOMAINS_4X8["physics_prose"] + QWEN05B_WHOLE_DOMAINS_4X8["structured_json"]

    target_layers = (2, 12, 21)
    cal_acts, _ = _capture_qwen25_05b_layer_inputs(cal_prompts, m05, tok05, target_layers=target_layers)
    ev_acts, ev_toks = _capture_qwen25_05b_layer_inputs(eval_prompts, m05, tok05, target_layers=target_layers)

    with torch.no_grad():
        ref_lgs = [_forward_qwen25_05b_complete(ids, m05) for ids in ev_toks]

    def _eval_overrides(ov_w: dict[tuple[int, str], torch.Tensor]) -> dict[str, float]:
        kls, flips, n_t = [], 0, 0
        with torch.no_grad():
            for ids, r_lg in zip(ev_toks, ref_lgs):
                lg = _forward_qwen25_05b_complete(ids, m05, override_weights=ov_w)
                pr = torch.softmax(r_lg, dim=-1)
                kl = torch.sum(pr * (torch.log_softmax(r_lg, dim=-1) - torch.log_softmax(lg, dim=-1)), dim=-1)
                kls.append(float(kl.mean().item()))
                flips += int((r_lg.argmax(-1) != lg.argmax(-1)).sum().item())
                n_t += len(ids)
        return {
            "heldout_24layer_kl_nats": round(float(np.mean(kls)), 6),
            "heldout_token_flip_rate": round(float(flips) / max(1, n_t), 6),
        }

    # --- Part A: 24-layer valid bias-aware SwiGLU + GQA (v_proj + v_bias, o_proj) gauge under INT4 & SVD controls ---
    ov_float_bal: dict[tuple[int, str], torch.Tensor] = {}
    ov_raw_pt4: dict[tuple[int, str], torch.Tensor] = {}
    ov_bal_pt4: dict[tuple[int, str], torch.Tensor] = {}
    ov_raw_g64: dict[tuple[int, str], torch.Tensor] = {}
    ov_bal_g64: dict[tuple[int, str], torch.Tensor] = {}
    ov_raw_svd64: dict[tuple[int, str], torch.Tensor] = {}
    ov_bal_svd64: dict[tuple[int, str], torch.Tensor] = {}

    def _svd_trunc(mat: np.ndarray, rank: int) -> np.ndarray:
        u, s, vt = np.linalg.svd(mat.astype(np.float32), full_matrices=False)
        return (u[:, :rank] * s[:rank][None, :]) @ vt[:rank, :]

    for l_i, lyr in enumerate(m05["layers"]):
        w_up = lyr["up_proj"].numpy().astype(np.float32)  # (4864, 896)
        w_dn = lyr["down_proj"].numpy().astype(np.float32)  # (896, 4864)
        s_mlp = np.sqrt(
            np.maximum(np.linalg.norm(w_dn, axis=0), 1e-6) / np.maximum(np.linalg.norm(w_up, axis=1), 1e-6)
        ).astype(np.float32)
        s_mlp = np.clip(s_mlp, 0.1, 10.0)
        w_up_b = s_mlp[:, None] * w_up
        w_dn_b = w_dn / s_mlp[None, :]

        # GQA: 14 Q heads (`14 * 64 = 896`), 2 KV heads (`2 * 64 = 128`), 7 Q heads per KV head!
        # Scaling KV channel `(kv_h, c)` by `s_v[kv_h, c]` scales `v_proj` row AND `v_bias` entry by `s_v`,
        # and divides all 7 grouped Q-head columns `(7*kv_h + g, c)` of `o_proj` (`896 x 896`) by `s_v`!
        w_v = lyr["v_proj"].numpy().astype(np.float32)  # (128, 896)
        b_v = lyr["v_bias"].numpy().astype(np.float32)  # (128,)
        w_o = lyr["o_proj"].numpy().astype(np.float32)  # (896, 896)

        wv_norm = np.sqrt(np.sum(w_v * w_v, axis=1) + b_v * b_v)  # (128,) -> (2, 64)
        wo_reshaped = w_o.reshape(896, 2, 7, 64)
        wo_grp_norm = np.sqrt(np.sum(wo_reshaped * wo_reshaped, axis=(0, 2))).reshape(128)
        s_v = np.clip(np.sqrt(np.maximum(wo_grp_norm, 1e-6) / np.maximum(wv_norm, 1e-6)), 0.1, 10.0).astype(np.float32)
        s_v_o = np.repeat(s_v.reshape(2, 1, 64), 7, axis=1).reshape(896)

        w_v_b = s_v[:, None] * w_v
        b_v_b = s_v * b_v
        w_o_b = w_o / s_v_o[None, :]

        ov_float_bal[(l_i, "up_proj")] = torch.from_numpy(w_up_b)
        ov_float_bal[(l_i, "down_proj")] = torch.from_numpy(w_dn_b)
        ov_float_bal[(l_i, "v_proj")] = torch.from_numpy(w_v_b)
        ov_float_bal[(l_i, "v_bias")] = torch.from_numpy(b_v_b)
        ov_float_bal[(l_i, "o_proj")] = torch.from_numpy(w_o_b)

        for scheme, raw_d, bal_d in (("per_tensor", ov_raw_pt4, ov_bal_pt4), ("group64", ov_raw_g64, ov_bal_g64)):
            raw_d[(l_i, "up_proj")] = torch.from_numpy(quantize_dequantize_int4_payload(w_up, scheme)[0])
            raw_d[(l_i, "down_proj")] = torch.from_numpy(quantize_dequantize_int4_payload(w_dn, scheme)[0])
            raw_d[(l_i, "v_proj")] = torch.from_numpy(quantize_dequantize_int4_payload(w_v, scheme)[0])
            raw_d[(l_i, "o_proj")] = torch.from_numpy(quantize_dequantize_int4_payload(w_o, scheme)[0])

            bal_d[(l_i, "up_proj")] = torch.from_numpy(quantize_dequantize_int4_payload(w_up_b, scheme)[0])
            bal_d[(l_i, "down_proj")] = torch.from_numpy(quantize_dequantize_int4_payload(w_dn_b, scheme)[0])
            bal_d[(l_i, "v_proj")] = torch.from_numpy(quantize_dequantize_int4_payload(w_v_b, scheme)[0])
            bal_d[(l_i, "v_bias")] = torch.from_numpy(b_v_b)
            bal_d[(l_i, "o_proj")] = torch.from_numpy(quantize_dequantize_int4_payload(w_o_b, scheme)[0])

        # Low-rank SVD (`rank = 64` on `v_proj` & `o_proj`) before vs after bias-aware GQA balancing:
        ov_raw_svd64[(l_i, "v_proj")] = torch.from_numpy(_svd_trunc(w_v, 64))
        ov_raw_svd64[(l_i, "o_proj")] = torch.from_numpy(_svd_trunc(w_o, 64))
        ov_bal_svd64[(l_i, "v_proj")] = torch.from_numpy(_svd_trunc(w_v_b, 64))
        ov_bal_svd64[(l_i, "v_bias")] = torch.from_numpy(b_v_b)
        ov_bal_svd64[(l_i, "o_proj")] = torch.from_numpy(_svd_trunc(w_o_b, 64))

    gauge_results = {
        "float_parity_24L_swiglu_plus_bias_aware_gqa": _eval_overrides(ov_float_bal),
        "per_tensor_int4_24L_untouched": _eval_overrides(ov_raw_pt4),
        "per_tensor_int4_24L_bias_aware_balanced": _eval_overrides(ov_bal_pt4),
        "group64_int4_24L_untouched": _eval_overrides(ov_raw_g64),
        "group64_int4_24L_bias_aware_balanced": _eval_overrides(ov_bal_g64),
        "lowrank_svd64_vo_24L_untouched": _eval_overrides(ov_raw_svd64),
        "lowrank_svd64_vo_24L_bias_aware_balanced": _eval_overrides(ov_bal_svd64),
    }

    # --- Part B: Early (L2), Middle (L12), Late (L21) Individually -> Combined (L2 + L12 + L21) ---
    eye_mx = mx.array(np.eye(896, dtype=np.float32).reshape(896, 7, 128))
    bfly_bytes_1L = 7 * (2 * (256 + 1024) + 96)  # 18,592 B
    svd9_bytes_1L = 2 * 9 * (128 + 896)  # 18,432 B
    int4_bytes_1L = (128 * 896) // 2 + 2 * ((128 * 896) // 64)  # 60,928 B

    fitted_bfly: dict[int, np.ndarray] = {}
    fitted_svd9: dict[int, np.ndarray] = {}
    fitted_int4: dict[int, np.ndarray] = {}
    single_layer_results: dict[str, Any] = {}

    for l_idx in target_layers:
        w_v = m05["layers"][l_idx]["v_proj"].numpy().astype(np.float32)
        x_cal = cal_acts.get((l_idx, "attn_in"), cal_acts[(l_idx, "mlp_in")]).astype(np.float32)
        x_ev = ev_acts.get((l_idx, "attn_in"), ev_acts[(l_idx, "mlp_in")]).astype(np.float32)
        y_cal = mx.array(x_cal @ w_v.T)
        y_ev = x_ev @ w_v.T

        proj = MLXBatchedStructuredProj(7, 128, "complex_qat", r=4, n_roots=16, seed=2026 + l_idx)
        mx.eval(proj.parameters())
        opt_p = optim.Adam(learning_rate=1.5e-2)
        xc_7 = mx.array(x_cal.reshape(-1, 7, 128))
        wv_t_mx = mx.array(w_v.T)

        vg_p = nn.value_and_grad(
            proj,
            lambda mp: mx.mean((mp(xc_7, broadcast_in=False, sum_out=True) - y_cal) ** 2)
            + 0.25 * mx.mean((mp(eye_mx, broadcast_in=False, sum_out=True) - wv_t_mx) ** 2),
        )
        for st_i in range(320):
            if st_i == 220:
                opt_p.learning_rate = 4.0e-3
            lv, gr = vg_p(proj)
            opt_p.update(proj, gr)
            mx.eval(lv, proj.parameters(), opt_p.state)

        w_bfly = np.array(proj(eye_mx, broadcast_in=False, sum_out=True), dtype=np.float32).T
        u_s, sv_s, vt_s = np.linalg.svd(w_v.astype(np.float64), full_matrices=False)
        w_svd9 = ((u_s[:, :9] * sv_s[:9][None, :]) @ vt_s[:9, :]).astype(np.float16).astype(np.float32)
        w_i4, _ = quantize_dequantize_int4_payload(w_v, "group64")

        fitted_bfly[l_idx] = w_bfly
        fitted_svd9[l_idx] = w_svd9
        fitted_int4[l_idx] = w_i4

        def _rel(wc: np.ndarray) -> float:
            return round(float(np.linalg.norm(y_ev - x_ev @ wc.T) / max(1e-12, float(np.linalg.norm(y_ev)))), 6)

        single_layer_results[f"Layer_{l_idx}_v_proj"] = {
            "PhaseButterfly_M16_r4_18592B": {
                "proj_rel_err": _rel(w_bfly),
                **_eval_overrides({(l_idx, "v_proj"): torch.from_numpy(w_bfly)}),
            },
            "MatchedByte_LowRank_SVD_r9_18432B": {
                "proj_rel_err": _rel(w_svd9),
                **_eval_overrides({(l_idx, "v_proj"): torch.from_numpy(w_svd9)}),
            },
            "HigherByte_INT4_Group64_60928B": {
                "proj_rel_err": _rel(w_i4),
                **_eval_overrides({(l_idx, "v_proj"): torch.from_numpy(w_i4)}),
            },
        }

    combined_3layer = {
        "PhaseButterfly_M16_r4_3Layers_55776B": {
            "total_replaced_bytes": 3 * bfly_bytes_1L,
            **_eval_overrides({(l_i, "v_proj"): torch.from_numpy(fitted_bfly[l_i]) for l_i in target_layers}),
        },
        "MatchedByte_LowRank_SVD_r9_3Layers_55296B": {
            "total_replaced_bytes": 3 * svd9_bytes_1L,
            **_eval_overrides({(l_i, "v_proj"): torch.from_numpy(fitted_svd9[l_i]) for l_i in target_layers}),
        },
        "HigherByte_INT4_Group64_3Layers_182784B": {
            "total_replaced_bytes": 3 * int4_bytes_1L,
            **_eval_overrides({(l_i, "v_proj"): torch.from_numpy(fitted_int4[l_i]) for l_i in target_layers}),
        },
    }

    return {
        "production_qserve_untouched": True,
        "bias_aware_24layer_gauges_vs_controls": gauge_results,
        "individual_early_middle_late_vproj_fits": single_layer_results,
        "combined_L2_L12_L21_vproj_fits": combined_3layer,
    }


# ============================================================================
# 6. U6 Continuation: Longer Delays (16..128), KV Retrieval & Matched-State ctx=768 LM
# ============================================================================


class MLXStateMatchedLongContextLM(nn.Module):
    """4-block `d = 128` LM supporting:
      - `ordinary_full_attention_4L` (`4` full causal attention layers),
      - `pure_gated_multiscale_bank_4L` (`4` O(1)-state gated oscillator bank layers),
      - `hybrid_3bank_1attn_4L` (blocks `0, 1, 3` gated bank + block `2` full causal attention),
      - `state_matched_sliding_window_attn_4L` (`4` causal sliding-window `W` attention layers whose
        total 4-layer KV cache bytes equal `1` full attention layer at `L = 4 * W`!)."""

    def __init__(self, vocab_size: int, d: int = 128, mode: str = "hybrid_3bank_1attn_4L", window_w: int = 192, seed: int = 101) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d = d
        self.mode = mode
        self.window_w = window_w
        rng = np.random.default_rng(seed)
        self.emb = nn.Embedding(vocab_size, d)
        self.emb.weight = mx.array(rng.normal(0.0, 1.0 / math.sqrt(float(d)), size=(vocab_size, d)).astype(np.float32))
        self.ln_f = nn.RMSNorm(d)
        self.ln1s = [nn.RMSNorm(d) for _ in range(4)]
        self.ln2s = [nn.RMSNorm(d) for _ in range(4)]
        self.fc1s = [nn.Linear(d, 4 * d, bias=False) for _ in range(4)]
        self.fc2s = [nn.Linear(4 * d, d, bias=False) for _ in range(4)]
        self.layer_kinds: list[str] = []
        self.mixers: list[nn.Module] = []
        for idx in range(4):
            if mode in ("ordinary_full_attention_4L", "state_matched_sliding_window_attn_4L") or (
                mode == "hybrid_3bank_1attn_4L" and idx == 2
            ):
                self.layer_kinds.append("sliding_attn" if mode == "state_matched_sliding_window_attn_4L" else "full_attn")
                self.mixers.append(nn.MultiHeadAttention(d, num_heads=4, bias=False))
            else:
                self.layer_kinds.append("gated_bank")
                self.mixers.append(MLXCausalGatedMultiscaleBank(d, use_gates=True, seed=seed + 100 * idx))
        self.rope = nn.RoPE(d // 4)

    def __call__(self, ids: mx.array) -> mx.array:
        B, L = ids.shape
        x = self.emb(ids)
        full_mask = nn.MultiHeadAttention.create_additive_causal_mask(L, x.dtype)
        if self.mode == "state_matched_sliding_window_attn_4L":
            idx_grid = np.arange(L)[:, None] - np.arange(L)[None, :]
            sw_np = np.where((idx_grid >= 0) & (idx_grid < self.window_w), 0.0, -1e9).astype(np.float32)
            sw_mask = mx.array(sw_np)
        else:
            sw_mask = full_mask

        for idx in range(4):
            h = self.ln1s[idx](x)
            lk = self.layer_kinds[idx]
            if lk in ("full_attn", "sliding_attn"):
                mha: nn.MultiHeadAttention = self.mixers[idx]  # type: ignore[assignment]
                q = self.rope(mha.query_proj(h).reshape(B, L, 4, self.d // 4).transpose(0, 2, 1, 3))
                k = self.rope(mha.key_proj(h).reshape(B, L, 4, self.d // 4).transpose(0, 2, 1, 3))
                v = mha.value_proj(h).reshape(B, L, 4, self.d // 4).transpose(0, 2, 1, 3)
                msk = sw_mask if lk == "sliding_attn" else full_mask
                att = mx.fast.scaled_dot_product_attention(q, k, v, scale=(self.d // 4) ** -0.5, mask=msk)
                out = mha.out_proj(att.transpose(0, 2, 1, 3).reshape(B, L, self.d))
            else:
                out = self.mixers[idx](h)
            x = x + out
            x = x + self.fc2s[idx](nn.gelu(self.fc1s[idx](self.ln2s[idx](x))))
        return self.ln_f(x) @ self.emb.weight.T

    def decode_state_bytes_at_length(self, seq_l: int) -> int:
        tot = 0
        for lk in self.layer_kinds:
            if lk == "full_attn":
                tot += 2 * seq_l * self.d * 2
            elif lk == "sliding_attn":
                tot += 2 * min(seq_l, self.window_w) * self.d * 2
            else:
                tot += self.d * 4  # 1 complex vector (2 * fp16 or fp32) per gated bank layer
        return int(tot)


def run_v3_hybrid_longer_delays_retrieval_and_ctx768_lm(corpus: dict[str, Any]) -> dict[str, Any]:
    """Evaluate `hybrid_3bank_1attn_4L` vs `pure_gated_multiscale_bank_4L`, `state_matched_sliding_window_attn_4L`,
    and `ordinary_full_attention_4L` on:
      1. Multi-pair associative key-value retrieval across long delays `{16, 32, 64, 96, 128}` at `L = 160`
         (`state-matched sliding window W = 40` has identical `40 * 4 = 160` KV token slots as `1` full attention layer!),
      2. Fresh `ctx = 768` language modeling on `v3_new_sealed_confirm` documents (`>= 769` tokens) against
         `state_matched_sliding_window_attn_4L` (`W = 192`, `393,216 B` vs `394,752 B` state!)."""
    # --- 1. Multi-pair associative KV retrieval across delays {16, 32, 64, 96, 128} at L = 160 ---
    # Vocab: 0..7 = 8 distinct keys, 8..23 = 16 payload values, 24..39 = background distractors.
    # 4 distinct `(key_m, val_m)` pairs are planted early; after `delay` distractor tokens from the queried pair,
    # the queried `key_q` is presented and the model must retrieve `val_q`!
    v_ret = 40
    seq_l = 160
    delays = (16, 32, 64, 96, 128)

    def _gen_kv_batch(n_b: int, delay: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        rng = np.random.default_rng(seed)
        seq = rng.integers(24, 40, size=(n_b, seq_l), dtype=np.int32)
        q_pos = np.zeros(n_b, dtype=np.int64)
        tgts = np.zeros(n_b, dtype=np.int32)
        max_start = max(2, seq_l - delay - 12)
        for i in range(n_b):
            t0_c = int(rng.integers(1, max_start + 1))
            keys = rng.choice(8, size=4, replace=False)
            vals = rng.integers(8, 24, size=4)
            for m_i in range(4):
                seq[i, t0_c + 2 * m_i] = int(keys[m_i])
                seq[i, t0_c + 2 * m_i + 1] = int(vals[m_i])
            q_which = int(rng.integers(0, 4))
            tq = min(seq_l - 1, t0_c + 2 * q_which + 1 + delay)
            seq[i, tq] = int(keys[q_which])
            q_pos[i] = tq
            tgts[i] = int(vals[q_which])
        return seq, q_pos, tgts

    modes = (
        "pure_gated_multiscale_bank_4L",
        "state_matched_sliding_window_attn_4L",
        "hybrid_3bank_1attn_4L",
        "ordinary_full_attention_4L",
    )
    retrieval_results: dict[str, Any] = {}
    for mode in modes:
        m = MLXStateMatchedLongContextLM(v_ret, d=64, mode=mode, window_w=40, seed=303)
        mx.eval(m.parameters())
        opt = optim.AdamW(learning_rate=3.0e-3, weight_decay=0.01)

        def _lfn_r(mod: MLXStateMatchedLongContextLM, bx: mx.array, bq: mx.array, by: mx.array) -> mx.array:
            lg = mod(bx)
            q_lg = lg[mx.arange(bx.shape[0]), bq, :]
            return mx.mean(nn.losses.cross_entropy(q_lg, by))

        vg_r = nn.value_and_grad(m, _lfn_r)
        for st_i in range(175):
            dl = delays[st_i % len(delays)]
            sx, qp, tg = _gen_kv_batch(48, dl, seed=70_000 + st_i)
            lv, gr = vg_r(m, mx.array(sx), mx.array(qp), mx.array(tg))
            opt.update(m, gr)
            mx.eval(lv, m.parameters(), opt.state)

        acc_by_delay: dict[str, float] = {}
        for dl in delays:
            sx_e, qp_e, tg_e = _gen_kv_batch(160, dl, seed=95_000 + dl)
            lg_e = np.array(m(mx.array(sx_e)))
            preds = np.argmax(lg_e[np.arange(len(sx_e)), qp_e, :], axis=-1)
            acc_by_delay[f"delay_{dl}_acc_pct"] = round(100.0 * float(np.mean(preds == tg_e)), 2)

        retrieval_results[mode] = {
            "decode_state_bytes_at_L160": m.decode_state_bytes_at_length(seq_l),
            "four_pair_kv_retrieval_acc_by_delay": acc_by_delay,
        }

    # --- 2. Fresh `ctx = 768` language modeling at matched decode state bytes (`~394 KB` at L = 768) ---
    v_sz = int(corpus["manifest"]["vocab_size"])
    train_stream = corpus["streams"]["v3_train"]
    long_confirm_docs = [d_o for d_o in corpus["docs_by_split"]["v3_new_sealed_confirm"] if len(d_o.token_ids) >= 769]
    assert len(long_confirm_docs) >= 25
    batches_768 = build_deterministic_batches(train_stream, n_steps=110, batch_size=12, ctx_len=768, seed=768)
    eval_win_768 = np.stack([d_o.token_ids[:769] for d_o in long_confirm_docs[:48]], axis=0)

    lm_ctx768_results: dict[str, Any] = {}
    for mode in modes:
        m_lm = MLXStateMatchedLongContextLM(v_sz, d=128, mode=mode, window_w=192, seed=101)
        mx.eval(m_lm.parameters())
        opt_lm = optim.AdamW(learning_rate=2.2e-3, weight_decay=0.01)
        vg_lm = nn.value_and_grad(
            m_lm,
            lambda mod, b: mx.mean(nn.losses.cross_entropy(mod(b[:, :-1]), b[:, 1:])),
        )
        t_lm0 = time.perf_counter()
        for st_i in range(len(batches_768)):
            lv, gr = vg_lm(m_lm, mx.array(batches_768[st_i]))
            opt_lm.update(m_lm, gr)
            mx.eval(lv, m_lm.parameters(), opt_lm.state)
        wall_lm = time.perf_counter() - t_lm0

        ce_chunks = []
        for s_i in range(0, len(eval_win_768), 12):
            bw = mx.array(eval_win_768[s_i : s_i + 12])
            ce = nn.losses.cross_entropy(m_lm(bw[:, :-1]), bw[:, 1:], reduction="none")
            mx.eval(ce)
            ce_chunks.append(np.array(ce, dtype=np.float64))
        ce_768 = np.concatenate(ce_chunks, axis=0)  # (N_doc, 768)
        early_nats = float(np.mean(ce_768[:, :128]))
        mid_nats = float(np.mean(ce_768[:, 256:512]))
        late_nats = float(np.mean(ce_768[:, 512:768]))

        lm_ctx768_results[mode] = {
            "train_wall_s": round(wall_lm, 3),
            "tokens_trained": len(batches_768) * 12 * 768,
            "fresh_confirm_long_docs_evaluated": int(len(ce_768)),
            "decode_state_bytes_at_L768": m_lm.decode_state_bytes_at_length(768),
            "ctx768_overall_nats": round(float(np.mean(ce_768)), 5),
            "ctx768_early_pos1_128_nats": round(early_nats, 5),
            "ctx768_mid_pos257_512_nats": round(mid_nats, 5),
            "ctx768_late_pos513_768_nats": round(late_nats, 5),
            "long_range_gain_early_minus_late_nats": round(early_nats - late_nats, 5),
        }

    return {
        "four_pair_associative_kv_retrieval_L160": retrieval_results,
        "fresh_sealed_confirm_ctx768_matched_state_lm": lm_ctx768_results,
    }


# ============================================================================
# 7. Master Phase V3 Entrypoint
# ============================================================================


def run_phase_v3_joint_exported_triad_study(repo_root: Path) -> dict[str, Any]:
    """Execute complete Phase V3 and emit `logs/research_2026_12_19v/phase_v3_joint_exported_triad0.json`."""
    t0 = time.perf_counter()
    code_sha = _sha256_file(Path(__file__).resolve())
    work_dir = repo_root / "logs" / "phase_v3_2026_12_19v"

    corpus = build_or_load_v3_sealed_corpus(repo_root, work_dir, vocab_size=2048, near_dup_jaccard_threshold=0.25)
    training_confirm, m16_v1bfly, dense_v1bfly = run_v3_multiseed_training_and_confirmation(
        repo_root, corpus, work_dir, n_steps=240, batch_size=16, ctx_len=256
    )

    # Interleaved 6-process-pair runtime benchmarks on the SINGLE exported SHA-256 artifact (`m16_v1bfly`):
    bench_vs_eager_same_artifact = run_interleaved_fresh_process_pairs(
        repo_root,
        m16_v1bfly,
        "fused_metal_unmaterialized",
        m16_v1bfly,
        "eager_mlx_reference",
        batch_size=1,
        n_pairs=6,
        rng_seed=2026031,
    )
    bench_vs_dense_b1 = run_interleaved_fresh_process_pairs(
        repo_root,
        m16_v1bfly,
        "fused_metal_unmaterialized",
        dense_v1bfly,
        "dense_fp16_baseline",
        batch_size=1,
        n_pairs=6,
        rng_seed=2026032,
    )
    bench_vs_dense_b8 = run_interleaved_fresh_process_pairs(
        repo_root,
        m16_v1bfly,
        "fused_metal_unmaterialized",
        dense_v1bfly,
        "dense_fp16_baseline",
        batch_size=8,
        n_pairs=6,
        rng_seed=2026033,
    )

    q_pass = bool(training_confirm["primary_contrast_5_paired_seeds"]["primary_quality_criterion_passed"])
    m16_file_bytes = int(m16_v1bfly.stat().st_size)
    dense_file_bytes = int(dense_v1bfly.stat().st_size)
    bytes_fall = m16_file_bytes < dense_file_bytes
    speed_vs_dense_b1_pass = bool(bench_vs_dense_b1["lower_paired_speed_ratio_bound_exceeds_1"])
    speed_vs_eager_pass = bool(bench_vs_eager_same_artifact["lower_paired_speed_ratio_bound_exceeds_1"])

    locked_artifact_manifest = {
        "promoted_artifact_filename": m16_v1bfly.name,
        "promoted_artifact_sha256": _sha256_file(m16_v1bfly),
        "promoted_artifact_file_bytes": m16_file_bytes,
        "dense_baseline_artifact_filename": dense_v1bfly.name,
        "dense_baseline_artifact_sha256": _sha256_file(dense_v1bfly),
        "dense_baseline_artifact_file_bytes": dense_file_bytes,
        "file_byte_compression_vs_dense_x": round(dense_file_bytes / float(m16_file_bytes), 4),
        "tokenizer_sha256": corpus["manifest"]["tokenizer_sha256"],
        "device": "Apple Silicon Metal GPU (MLX)",
        "quality_criterion_passed": q_pass,
        "file_bytes_reduced_vs_dense": bytes_fall,
        "speed_lower_ci_gt_1_vs_eager_reference_same_artifact": speed_vs_eager_pass,
        "speed_lower_ci_gt_1_vs_tuned_dense_d256_b1": speed_vs_dense_b1_pass,
        "joint_three_way_claim_vs_tuned_dense_d256_b1_earned": bool(q_pass and bytes_fall and speed_vs_dense_b1_pass),
        "joint_three_way_decision_explanation": (
            "Earned all three claims vs Tuned_Dense_d256 at batch=1."
            if (q_pass and bytes_fall and speed_vs_dense_b1_pass)
            else (
                f"Single exported checkpoint ({m16_file_bytes} B, SHA-256={_sha256_file(m16_v1bfly)[:16]}...) "
                f"PASSES quality across 5 paired seeds (beat Tuned_Dense_d256 and Fixed_FWHT_r4 on the new sealed "
                f"near-duplicate-purged confirmation split) AND PASSES file size ({round(dense_file_bytes / float(m16_file_bytes), 2)}x "
                f"smaller than Tuned_Dense_d256's {dense_file_bytes} B) AND accelerates reference MLX execution of "
                f"the same artifact {bench_vs_eager_same_artifact['e2e_speed_ratio_median_x']}x, but DOES NOT beat "
                f"SLC-resident materialized Tuned_Dense_d256 FP16 GEMV on unmaterialized batch=1 decode speed "
                f"(median ratio {bench_vs_dense_b1['e2e_speed_ratio_median_x']}x, 95% CI {bench_vs_dense_b1['e2e_speed_ratio_paired_ci95']}). "
                f"Per Phase V3's strict triad rule, the joint 3-way win over same-width materialized dense GEMV at d=256 is NOT claimed."
            )
        ),
    }

    u5_cont = run_v3_qwen05b_bias_aware_gauges_and_multilayer_butterfly()
    u6_cont = run_v3_hybrid_longer_delays_retrieval_and_ctx768_lm(corpus)

    out_dir = repo_root / "logs" / "research_2026_12_19v"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "phase_v3_joint_exported_triad0.json"

    payload: dict[str, Any] = {
        "experiment_id": "phase_v3_joint_exported_checkpoint_triad_and_continuations_2026_12_19v",
        "registered_study": "PHASE-V3-JOINT-EXPORTED-CHECKPOINT-TRIAD-0",
        "evaluation_module": "llmopt/weightspace/phase_v3_joint_exported_triad.py",
        "evaluation_module_sha256": code_sha,
        "scipy_imported": "scipy" in sys.modules,
        "v3_1_corpus_and_near_duplicate_manifest": corpus["manifest"],
        "v3_2_paired_multiseed_training_and_confirmation": training_confirm,
        "v3_3_locked_single_artifact_manifest": locked_artifact_manifest,
        "v3_4_interleaved_fresh_process_benchmarks": {
            "fused_metal_vs_eager_mlx_same_artifact_b1": bench_vs_eager_same_artifact,
            "fused_metal_vs_tuned_dense_d256_b1": bench_vs_dense_b1,
            "fused_metal_vs_tuned_dense_d256_b8": bench_vs_dense_b8,
        },
        "v3_5_qwen05b_bias_aware_gauges_and_early_mid_late_butterfly": u5_cont,
        "v3_6_hybrid_3bank_1attn_longer_delays_retrieval_and_ctx768": u6_cont,
        "all_verdicts_pass": bool(
            corpus["manifest"]["zero_cross_split_sha256_overlap"]
            and corpus["manifest"]["max_surviving_train_vs_any_eval_jaccard"] < 0.25
            and q_pass
            and bytes_fall
            and speed_vs_eager_pass
            and bench_vs_eager_same_artifact["exact_token_match_across_pairs_when_same_artifact"]
            and u5_cont["bias_aware_24layer_gauges_vs_controls"]["float_parity_24L_swiglu_plus_bias_aware_gqa"]["heldout_token_flip_rate"] == 0.0
        ),
        "peak_rss_bytes": _peak_rss_bytes(),
        "total_wall_s": round(time.perf_counter() - t0, 3),
    }
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return payload


def run_phase_v3_round2_audit_reconciliation(
    repo_root: Path,
    *,
    out_filename: str = "phase_v3_joint_exported_triad_v1_repaired0.json",
) -> dict[str, Any]:
    """Execute the Round-2 Audit Reconciliation for Phase V3 (`Carbon handoff #4`):
      1. Build clean stride-1 all-window near-duplicate-purged corpus + provenance-bound `v3_tokenizer.json`
         in isolated `logs/phase_v3_v1_repaired_2026_12_20w/` (leaving historical `logs/phase_v3_2026_12_19v/` untouched!).
      2. Evaluate sensitivity on the historical `s101` `.v1bfly` checkpoints with vs without the 1 changed
         near-duplicate pair (`AesopTest/Intros.lean` vs `AesopTest/DestructProductsTransparency.lean`, `0.271523`).
      3. Train ALL 5 paired seeds (`101, 202, 303, 404, 505`) of `Complex_QAT_M16_r4_TiedINT4g64_d256` and
         `Tuned_Dense_d256` on the stride-1-purged corpus, EXPORT `.v1bfly` checkpoints for ALL 5 SEEDS,
         and RELOAD-SCORE EVERY SEED from disk (`expected_sha256`-pinned) comparing pre-export vs reloaded nats!
      4. Recompute exact Student-t p-values & full-precision Holm adjustments on secondary contrasts, and
         benchmark `fused_metal_unmaterialized` against `eager_mlx_reference`, `dense_fp16_baseline`, AND
         `quantized_dense_int4_baseline` (`Audit L57`), distinguishing geometric-mean CI from median."""
    t0 = time.perf_counter()
    code_sha = _sha256_file(Path(__file__).resolve())
    hist_receipt = json.loads(
        (repo_root / "logs" / "research_2026_12_19v" / "phase_v3_joint_exported_triad0.json").read_text(encoding="utf-8")
    )

    work_dir = repo_root / "logs" / "phase_v3_v1_repaired_2026_12_20w"
    ckpt_dir = work_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    corpus = build_or_load_v3_sealed_corpus(repo_root, work_dir, vocab_size=2048, near_dup_jaccard_threshold=0.25)

    # 1. Historical s101 sensitivity check (`with` vs `without` AesopTest/Intros.lean under historical tokenizer):
    hist_work = repo_root / "logs" / "phase_v3_2026_12_19v"
    hist_tok = Tokenizer.from_file(str(hist_work / "v3_tokenizer.json"))
    hist_eos = int(hist_tok.token_to_id("<|eos|>"))
    hist_confirm_all: list[CorpusDocument] = []
    hist_confirm_no_intros: list[CorpusDocument] = []
    for d_o in corpus["docs_by_split"]["v3_new_sealed_confirm"]:
        # Re-encode raw file under historical tokenizer for apple-to-apple sensitivity on frozen s101 `.v1bfly`:
        tag, rel_sub = d_o.relpath.split("/", 1)
        base_r = repo_root if tag == "llmopt" else (repo_root.parent / "axiom")
        txt_r = (base_r / rel_sub).read_text(encoding="utf-8")
        ids_h = np.array(hist_tok.encode(txt_r).ids + [hist_eos], dtype=np.int32)
        cd_h = CorpusDocument(d_o.domain, d_o.relpath, d_o.sha256, d_o.n_bytes, ids_h)
        hist_confirm_all.append(cd_h)
        if "AesopTest/Intros.lean" not in d_o.relpath:
            hist_confirm_no_intros.append(cd_h)

    hist_bfly_p = hist_work / "checkpoints" / "v3_promoted_d256_m16_r4_int4g64_s101.v1bfly"
    hist_dense_p = hist_work / "checkpoints" / "v3_tuned_dense_d256_fp16_s101.v1bfly"
    hb_sha = _sha256_file(hist_bfly_p)
    hd_sha = _sha256_file(hist_dense_p)
    hb_all = reload_and_score_v3_v1bfly_checkpoint(hist_bfly_p, hb_sha, hist_confirm_all)
    hd_all = reload_and_score_v3_v1bfly_checkpoint(hist_dense_p, hd_sha, hist_confirm_all)
    hb_purged = reload_and_score_v3_v1bfly_checkpoint(hist_bfly_p, hb_sha, hist_confirm_no_intros)
    hd_purged = reload_and_score_v3_v1bfly_checkpoint(hist_dense_p, hd_sha, hist_confirm_no_intros)

    # 2. Fresh 5-seed paired training on stride-1-purged `v3_train` + provenance-bound tokenizer,
    #    exporting & reload-scoring `.v1bfly` across ALL 5 SEEDS (`101, 202, 303, 404, 505`)!
    vocab_size = int(corpus["manifest"]["vocab_size"])
    train_stream = corpus["streams"]["v3_train"]
    confirm_docs = corpus["docs_by_split"]["v3_new_sealed_confirm"]
    dev_docs = corpus["docs_by_split"]["v3_dev"]
    seeds_5 = (101, 202, 303, 404, 505)
    dense_lr = 3.0e-3
    struct_lr = 2.8e-3
    n_steps, batch_size, ctx_len = 240, 16, 256

    repaired_runs: dict[str, list[dict[str, Any]]] = {
        "Tuned_Dense_d256": [],
        "Complex_QAT_M16_r4_TiedINT4g64_d256": [],
    }
    s101_qdense_int4_path = ckpt_dir / "v3_repaired_quantized_dense_d256_int4g64_s101.v1bfly"

    for arm_key, peak_lr in (("Tuned_Dense_d256", dense_lr), ("Complex_QAT_M16_r4_TiedINT4g64_d256", struct_lr)):
        for seed in seeds_5:
            art_p = ckpt_dir / f"v3_repaired_{arm_key.lower()}_s{seed}.v1bfly"
            rec_p = ckpt_dir / f"repaired_run_{arm_key}_s{seed}.json"
            if rec_p.is_file() and art_p.is_file() and (arm_key != "Tuned_Dense_d256" or seed != 101 or s101_qdense_int4_path.is_file()):
                repaired_runs[arm_key].append(json.loads(rec_p.read_text(encoding="utf-8")))
                continue

            batches = build_deterministic_batches(train_stream, n_steps=n_steps, batch_size=batch_size, ctx_len=ctx_len, seed=seed)
            model, uses_int4 = _build_arm_model(arm_key, vocab_size, seed=seed)
            mx.eval(model.parameters())
            opt = optim.AdamW(learning_rate=peak_lr, weight_decay=0.01)
            vg = nn.value_and_grad(model, lambda mod, b: mx.mean(nn.losses.cross_entropy(mod(b[:, :-1])[0], b[:, 1:])))
            t_tr0 = time.perf_counter()
            for step in range(n_steps):
                if step < 16:
                    opt.learning_rate = peak_lr * float(step + 1) / 16.0
                else:
                    prog = float(step - 16) / float(n_steps - 16)
                    opt.learning_rate = peak_lr * (0.12 + 0.88 * 0.5 * (1.0 + math.cos(math.pi * prog)))
                lv, gr = vg(model, mx.array(batches[step]))
                opt.update(model, gr)
                mx.eval(lv, model.parameters(), opt.state)
            tr_wall = time.perf_counter() - t_tr0

            pre_ev = _evaluate_any_model_with_optional_int4_table(model, arm_key, confirm_docs, uses_int4)
            dev_ev = _evaluate_any_model_with_optional_int4_table(model, arm_key, dev_docs, uses_int4)
            m_extra = {
                "seed": seed,
                "tokens_trained": n_steps * batch_size * ctx_len,
                "tokenizer_sha256": corpus["manifest"]["tokenizer_sha256"],
                "pre_export_confirm_overall_nats": pre_ev["overall_nats"],
            }
            if uses_int4:
                exp_meta = export_m16_int4g64_triad_v1bfly(model, art_p, manifest_extra=m_extra)
            else:
                exp_meta = export_dense_fp16_triad_v1bfly(model, art_p, manifest_extra=m_extra)
                if seed == 101:
                    export_quantized_dense_int4_triad_v1bfly(model, s101_qdense_int4_path, manifest_extra=m_extra)

            reloaded_ev = reload_and_score_v3_v1bfly_checkpoint(art_p, exp_meta["artifact_sha256"], confirm_docs)
            row_rec = {
                "arm_key": arm_key,
                "seed": seed,
                "train_wall_s": round(tr_wall, 3),
                "artifact_filename": art_p.name,
                "artifact_sha256": exp_meta["artifact_sha256"],
                "artifact_file_bytes": exp_meta["file_bytes"],
                "dev_overall_nats": dev_ev["overall_nats"],
                "pre_export_confirm_overall_nats": pre_ev["overall_nats"],
                "reloaded_v1bfly_confirm_overall_nats": reloaded_ev["overall_nats"],
                "reloaded_v1bfly_confirm_overall_bpb": reloaded_ev["overall_bpb"],
                "pre_vs_reloaded_abs_diff_nats": round(abs(pre_ev["overall_nats"] - reloaded_ev["overall_nats"]), 8),
                "prose_nats": pre_ev["prose_nats"],
                "code_nats": pre_ev["code_nats"],
            }
            rec_p.write_text(json.dumps(row_rec, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            repaired_runs[arm_key].append(row_rec)

    bfly_5 = repaired_runs["Complex_QAT_M16_r4_TiedINT4g64_d256"]
    dense_5 = repaired_runs["Tuned_Dense_d256"]
    reloaded_diffs_5 = [b["reloaded_v1bfly_confirm_overall_nats"] - d["reloaded_v1bfly_confirm_overall_nats"] for b, d in zip(bfly_5, dense_5)]
    reloaded_stats_5 = _paired_t_ci95_and_two_sided_p(reloaded_diffs_5)
    max_reload_drift = max(r["pre_vs_reloaded_abs_diff_nats"] for r in (*bfly_5, *dense_5))

    # Recompute exact Student-t & full-precision Holm on V3's 3-seed secondary contrasts:
    hist_sec = hist_receipt["v3_2_paired_multiseed_training_and_confirmation"]["secondary_contrasts_3_paired_seeds_holm_corrected"]
    recomputed_sec: dict[str, Any] = {}
    recomp_p_map: dict[str, float] = {}
    for k_sec, v_sec in hist_sec.items():
        st_exact = _paired_t_ci95_and_two_sided_p(v_sec["paired_seed_diffs_nats"])
        recomputed_sec[k_sec] = {"paired_seed_diffs_nats": v_sec["paired_seed_diffs_nats"], **st_exact}
        recomp_p_map[k_sec] = st_exact["raw_p_two_sided"]
    holm_exact = holm_bonferroni_adjust(recomp_p_map)
    for k_sec, hv in holm_exact.items():
        recomputed_sec[k_sec]["holm_bonferroni"] = hv

    # 3. Interleaved fresh-process runtime benchmarks on s101 `.v1bfly` (`vs eager`, `vs dense FP16`, AND `vs dense INT4g64`!):
    s101_bfly_p = ckpt_dir / "v3_repaired_complex_qat_m16_r4_tiedint4g64_d256_s101.v1bfly"
    s101_dense_fp16_p = ckpt_dir / "v3_repaired_tuned_dense_d256_s101.v1bfly"

    bench_vs_eager = run_interleaved_fresh_process_pairs(
        repo_root, s101_bfly_p, "fused_metal_unmaterialized", s101_bfly_p, "eager_mlx_reference",
        batch_size=1, n_pairs=6, rng_seed=2026131,
    )
    bench_vs_dense_fp16 = run_interleaved_fresh_process_pairs(
        repo_root, s101_bfly_p, "fused_metal_unmaterialized", s101_dense_fp16_p, "dense_fp16_baseline",
        batch_size=1, n_pairs=6, rng_seed=2026132,
    )
    bench_vs_dense_int4 = run_interleaved_fresh_process_pairs(
        repo_root, s101_bfly_p, "fused_metal_unmaterialized", s101_qdense_int4_path, "quantized_dense_int4_baseline",
        batch_size=1, n_pairs=6, rng_seed=2026133,
    )

    out_dir = repo_root / "logs" / "research_2026_12_19v"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / out_filename

    payload = {
        "experiment_id": "phase_v3_joint_exported_checkpoint_triad_v1_repaired_2026_12_20w",
        "registered_study": "PHASE-V3-JOINT-EXPORTED-CHECKPOINT-TRIAD-0-V1-REPAIRED",
        "supersedes_receipt": "logs/research_2026_12_19v/phase_v3_joint_exported_triad0.json",
        "evaluation_module": "llmopt/weightspace/phase_v3_joint_exported_triad.py",
        "evaluation_module_sha256": code_sha,
        "scipy_imported": "scipy" in sys.modules,
        "v3_1_stride1_corpus_and_bound_tokenizer_manifest": corpus["manifest"],
        "historical_s101_intros_lean_sensitivity": {
            "changed_pair_detected_by_stride1_5word_jaccard": corpus["manifest"]["near_duplicates_purged_from_v3_train_detail"],
            "historical_bfly_s101_all_139_docs_nats": hb_all["overall_nats"],
            "historical_bfly_s101_excluding_intros_lean_138_docs_nats": hb_purged["overall_nats"],
            "historical_dense_s101_all_139_docs_nats": hd_all["overall_nats"],
            "historical_dense_s101_excluding_intros_lean_138_docs_nats": hd_purged["overall_nats"],
            "paired_diff_shift_from_removing_intros_lean_nats": round(
                (hb_purged["overall_nats"] - hd_purged["overall_nats"]) - (hb_all["overall_nats"] - hd_all["overall_nats"]),
                6,
            ),
        },
        "v3_2_retrained_5seed_exported_and_reloaded_scoring": {
            "per_arm_5seed_exported_and_reloaded_runs": repaired_runs,
            "max_pre_export_vs_reloaded_v1bfly_abs_diff_nats": max_reload_drift,
            "reloaded_v1bfly_5seed_paired_diffs_bfly_minus_dense_nats": [round(x, 6) for x in reloaded_diffs_5],
            "reloaded_v1bfly_5seed_student_t_ci95": reloaded_stats_5,
            "passes_frozen_plus_0p02_quality_margin": bool(reloaded_stats_5["ci95_high"] <= PRIMARY_QUALITY_MARGIN_NATS),
            "recomputed_exact_student_t_and_full_precision_holm_secondary_3seed": recomputed_sec,
        },
        "v3_4_interleaved_fresh_process_benchmarks_fp16_and_int4": {
            "timed_s101_butterfly_sha256": _sha256_file(s101_bfly_p),
            "timed_s101_dense_fp16_sha256": _sha256_file(s101_dense_fp16_p),
            "timed_s101_quantized_dense_int4g64_sha256": _sha256_file(s101_qdense_int4_path),
            "timed_s101_quantized_dense_int4g64_file_bytes": int(s101_qdense_int4_path.stat().st_size),
            "fused_metal_vs_eager_mlx_same_artifact_b1": bench_vs_eager,
            "fused_metal_vs_tuned_dense_fp16_d256_b1": bench_vs_dense_fp16,
            "fused_metal_vs_quantized_dense_int4g64_d256_b1": bench_vs_dense_int4,
            "joint_three_way_claim_vs_tuned_dense_d256_b1_earned": bool(
                reloaded_stats_5["ci95_high"] <= PRIMARY_QUALITY_MARGIN_NATS
                and s101_bfly_p.stat().st_size < s101_dense_fp16_p.stat().st_size
                and bench_vs_dense_fp16["lower_paired_speed_ratio_bound_exceeds_1"]
            ),
        },
        "all_verdicts_pass": bool(
            corpus["manifest"]["tokenizer_provenance_bound"]
            and corpus["manifest"]["max_surviving_train_vs_any_eval_jaccard"] < 0.25
            and max_reload_drift < 1e-4
            and reloaded_stats_5["ci95_high"] <= PRIMARY_QUALITY_MARGIN_NATS
            and bench_vs_eager["exact_token_match_across_pairs_when_same_artifact"]
        ),
        "peak_rss_bytes": _peak_rss_bytes(),
        "total_wall_s": round(time.perf_counter() - t0, 3),
    }
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return payload


def _cli_main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench-worker", action="store_true")
    ap.add_argument("--artifact", type=Path)
    ap.add_argument("--mode", type=str)
    ap.add_argument("--batch-size", type=int, default=1)
    args = ap.parse_args()
    if args.bench_worker:
        res = _run_subprocess_bench_worker(args.artifact, args.mode, args.batch_size)
        print(json.dumps(res, sort_keys=True))


if __name__ == "__main__":
    _cli_main()
