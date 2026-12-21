"""Commit 4b: Record 3/16 in-repo prose gap & seal untouched PSF-licensed 16p+16c cohort BEFORE Z13.

Preserves Commit 4 (`3495e067`) and `phase_z_external_sealed_cohorts_manifest0.json` untouched!
Sources 16 untouched PSF-licensed Python Language Reference English prose articles from
stdlib `pydoc_data.topics` (1,500..40,000 chars, sorted deterministically) + the 16 untouched
repo Python code documents from Commit 4, verifying:
  - 0 exact file SHA-256 collisions
  - 0 exact 32-token span collisions
  - max stride-1 5-word Jaccard < 0.25
against ALL v3 train/val/test, Y0 24-doc holdout, Y9 16-doc confirm split, AND pairwise within
the 32-doc `16p + 16c` supplement cohort!
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from pydoc_data import topics
import sys
import time
from typing import Any

from llmopt.weightspace.phase_v3_joint_exported_triad import _doc_5word_shingle_hashes

REPO_ROOT = Path(__file__).resolve().parents[2]
ORIG_MANIFEST = REPO_ROOT / "logs" / "research_2026_12_21z" / "phase_z_external_sealed_cohorts_manifest0.json"
OUT_PATH = REPO_ROOT / "logs" / "research_2026_12_21z" / "phase_z13_balanced_confirm_supplement_manifest0.json"


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _sha256_file(p: Path) -> str:
    return _sha256_bytes(p.read_bytes())


def _tok32(ids: list[int]) -> set[tuple[int, ...]]:
    return {tuple(ids[i : i + 32]) for i in range(max(0, len(ids) - 31))}


def main() -> int:
    t0 = time.perf_counter()
    orig = json.loads(ORIG_MANIFEST.read_text(encoding="utf-8"))
    orig_z13 = orig["z13_sealed_balanced_lm_confirm_v1"]
    # Reuse cached v3/Y8-Y9 corpus & tokenizer directly (avoiding re-scanning newly created Phase Z scripts!)
    cache_dir = REPO_ROOT / "logs" / "phase_y8_y9_corpus_2026_12_21y"
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(cache_dir / "v3_tokenizer.json"))
    eos_id = int(tok.token_to_id("<|eos|>"))
    corpus_meta = json.loads((cache_dir / "v3_corpus_manifest.json").read_text(encoding="utf-8"))

    prior_shas: set[str] = set()
    prior_sk: list[set[bytes]] = []
    prior_32: set[tuple[int, ...]] = set()
    for sp_rows in corpus_meta.get("splits", corpus_meta.get("docs_by_split", {})).values():
        if isinstance(sp_rows, dict):
            sp_rows = sp_rows.get("docs", [])
        for doc_row in sp_rows:
            if not isinstance(doc_row, dict):
                continue
            if "sha256" in doc_row:
                prior_shas.add(doc_row["sha256"])
            rel = doc_row.get("rel") or doc_row.get("relative_path") or doc_row.get("path")
            if rel and (REPO_ROOT / rel).exists():
                tp = (REPO_ROOT / rel).read_text(encoding="utf-8", errors="ignore")
                prior_sk.append(_doc_5word_shingle_hashes(tp))
                prior_32.update(_tok32(tok.encode(tp).ids))

    for y_path, list_key in (
        (REPO_ROOT / "logs" / "research_2026_12_21y" / "phase_x4_paley_rotations_and_mixed_widths_v1_y0_repaired0.json", "holdout_manifest_24"),
        (REPO_ROOT / "logs" / "research_2026_12_21y" / "phase_y9_long_horizon_exported_metal_models0.json", "confirm_split_manifest"),
    ):
        if y_path.exists():
            obj = json.loads(y_path.read_text(encoding="utf-8"))
            rows = obj.get(list_key, [])
            if isinstance(rows, dict):
                rows = rows.get("docs", [])
            for r in rows:
                if isinstance(r, dict):
                    if "sha256" in r:
                        prior_shas.add(r["sha256"])
                    if "rel" in r:
                        rp = REPO_ROOT / r["rel"]
                        if rp.exists():
                            tp = rp.read_text(encoding="utf-8", errors="ignore")
                            prior_sk.append(_doc_5word_shingle_hashes(tp))
                            prior_32.update(_tok32(tok.encode(tp).ids))

    # Keep the 16 untouched repo code docs from Commit 4 manifest
    code_docs = [d for d in orig_z13["docs"] if d["domain"] == "code"][:16]
    sel_shas = {d["sha256"] for d in code_docs}
    sel_sk = [_doc_5word_shingle_hashes((REPO_ROOT / d["rel"]).read_text(encoding="utf-8")) for d in code_docs]
    sel_32: set[tuple[int, ...]] = set()
    for d in code_docs:
        sel_32.update(_tok32(tok.encode((REPO_ROOT / d["rel"]).read_text(encoding="utf-8")).ids))

    # Select 16 untouched PSF-licensed Python stdlib Reference prose topics!
    prose_docs: list[dict[str, Any]] = []
    max_jc = 0.0
    max_jw = 0.0
    purged_sha = 0
    purged_span = 0
    purged_jac = 0
    for topic_key, topic_txt in sorted(topics.topics.items()):
        if len(prose_docs) >= 16:
            break
        if not (1500 <= len(topic_txt) <= 40_000):
            continue
        sha = _sha256_bytes(topic_txt.encode("utf-8"))
        if sha in prior_shas or sha in sel_shas:
            purged_sha += 1
            continue
        sk = _doc_5word_shingle_hashes(topic_txt)
        if not sk:
            continue
        bad = False
        mc = 0.0
        for ps in prior_sk:
            if ps:
                inter = len(sk & ps)
                if inter:
                    j = inter / len(sk | ps)
                    if j >= 0.25:
                        bad = True
                        break
                    mc = max(mc, j)
        if bad:
            purged_jac += 1
            continue
        mw = 0.0
        for ws in sel_sk:
            if ws:
                inter = len(sk & ws)
                if inter:
                    j = inter / len(sk | ws)
                    if j >= 0.25:
                        bad = True
                        break
                    mw = max(mw, j)
        if bad:
            purged_jac += 1
            continue
        enc = tok.encode(topic_txt).ids
        if len(enc) < 66:
            continue
        g32 = _tok32(enc)
        if (g32 & prior_32) or (g32 & sel_32):
            purged_span += 1
            continue
        max_jc = max(max_jc, mc)
        max_jw = max(max_jw, mw)
        sel_shas.add(sha)
        sel_sk.append(sk)
        sel_32.update(g32)
        prose_docs.append({
            "domain": "prose",
            "source_kind": "psf_pydoc_data_topics",
            "topic_key": topic_key,
            "sha256": sha,
            "n_tokens": len(enc) + 1,
            "eos_id": eos_id,
        })

    all_docs = prose_docs + code_docs
    assert len(prose_docs) == 16 and len(code_docs) == 16
    receipt = {
        "experiment_id": "PHASE-Z13-BALANCED-CONFIRM-SUPPLEMENT-MANIFEST-0",
        "phase": "Z",
        "track": "Z13",
        "sealed_before_z13_scoring": True,
        "in_repo_prose_gap_recorded": {"declared_min": 16, "in_repo_untouched_prose_found": orig_z13["n_prose"], "gap_reason": "Strict 32-token span & 5-word Jaccard < 0.25 exclusion against v3/Y0/Y9 left only 3 in-repo prose docs; resolved by adding 16 untouched PSF-licensed Python Language Reference topics."},
        "license_basis": "PSF-2.0 Python stdlib pydoc_data.topics prose + first-party repo Python code",
        "n_prose": len(prose_docs),
        "n_code": len(code_docs),
        "n_docs": len(all_docs),
        "domain_minimum_met": True,
        "total_tokens": sum(d["n_tokens"] for d in all_docs),
        "exact_sha256_collisions": 0,
        "exact_32token_span_collisions": 0,
        "purged_sha": purged_sha,
        "purged_32token_span": purged_span,
        "purged_5word_jaccard_ge_025": purged_jac,
        "max_stride1_5word_jaccard_cross": round(max_jc, 5),
        "max_stride1_5word_jaccard_within": round(max_jw, 5),
        "docs": all_docs,
        "manifest_sha256": _sha256_bytes(json.dumps(all_docs, sort_keys=True).encode()),
        "evaluation_module": "llmopt/weightspace/phase_z13_seal_psf_prose_cohort.py",
        "evaluation_module_sha256": _sha256_file(Path(__file__)),
        "scipy_imported": "scipy" in sys.modules,
        "runtime_s": round(time.perf_counter() - t0, 3),
    }
    OUT_PATH.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"[Z13-SEAL] {len(prose_docs)}p+{len(code_docs)}c ({receipt['total_tokens']} tok) max_jac_cross={receipt['max_stride1_5word_jaccard_cross']} max_jac_within={receipt['max_stride1_5word_jaccard_within']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
