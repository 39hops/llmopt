"""Evaluate MARC v1 lossless mathematical corpus compression against stdlib
baselines (raw, gzip -9, bz2 -9, lzma -9) on 5 git-tracked mathematical
corpora plus a deterministic incompressible pseudorandom control.

Usage:
    .venv/bin/python scripts/bench_math_archive.py
"""
from __future__ import annotations

import bz2
import gzip
import hashlib
import json
import lzma
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from llmopt.archive import (  # noqa: E402
    MODE_MATH_ATOM_LAPLACE,
    MODE_MATH_ATOM_PPMC,
    MODE_STATIC_BYTE_O0,
    MODE_STRUCT_REWRITE_PPMC,
    compress_marc,
    decompress_marc,
    sha256_hex,
)

CORPORA = [
    ("axiom_phaseD_167", REPO / "data" / "axiom_phaseD_167.jsonl"),
    ("lean_certs_500", REPO / "data" / "lean_certs_500.jsonl"),
    ("champion_harvest", REPO / "data" / "champion_harvest.jsonl"),
    ("series_sample", REPO / "data" / "series_sample.jsonl"),
    ("micromodel_calc_l4_shard0", REPO / "data" / "micromodel_calc_l4_shard0.jsonl"),
]


def _bench_stdlib(name: str, raw: bytes, comp_fn, decomp_fn) -> dict:
    t0 = time.perf_counter()
    blob = comp_fn(raw)
    enc_s = time.perf_counter() - t0
    t1 = time.perf_counter()
    dec = decomp_fn(blob)
    dec_s = time.perf_counter() - t1
    if dec != raw:
        raise RuntimeError(f"{name}: round-trip mismatch")
    return {
        "codec": name,
        "total_archive_bytes": len(blob),
        "bpb_total": round((len(blob) * 8) / max(len(raw), 1), 4),
        "ratio_vs_raw": round(len(raw) / max(len(blob), 1), 4),
        "encode_s": round(enc_s, 4),
        "decode_s": round(dec_s, 4),
        "sha256_verified": sha256_hex(dec) == sha256_hex(raw),
    }


def _bench_marc(label: str, raw: bytes, mode: int, order: int = 3) -> dict:
    arc, meta = compress_marc(raw, mode=mode, order=order, allow_passthrough=True)
    t1 = time.perf_counter()
    dec = decompress_marc(arc)
    dec_s = time.perf_counter() - t1
    if dec != raw:
        raise RuntimeError(f"{label}: round-trip mismatch")
    meta["codec"] = label
    meta["decode_s"] = round(dec_s, 4)
    meta["sha256_verified"] = sha256_hex(dec) == sha256_hex(raw)
    return meta


def evaluate_corpus(name: str, raw: bytes, source_path: str) -> dict:
    raw_sha = sha256_hex(raw)
    runs = [
        _bench_stdlib("gzip_9", raw, lambda b: gzip.compress(b, 9), gzip.decompress),
        _bench_stdlib("bz2_9", raw, lambda b: bz2.compress(b, 9), bz2.decompress),
        _bench_stdlib("lzma_9", raw, lambda b: lzma.compress(b, preset=9), lzma.decompress),
        _bench_marc("marc_static_byte_o0", raw, MODE_STATIC_BYTE_O0, 0),
        _bench_marc("marc_atom_laplace_o2", raw, MODE_MATH_ATOM_LAPLACE, 2),
        _bench_marc("marc_atom_ppmc_o3", raw, MODE_MATH_ATOM_PPMC, 3),
        _bench_marc("marc_struct_ppmc_o3", raw, MODE_STRUCT_REWRITE_PPMC, 3),
    ]
    return {
        "corpus": name,
        "source": source_path,
        "raw_bytes": len(raw),
        "raw_sha256": raw_sha,
        "runs": runs,
    }


def main() -> None:
    out_dir = REPO / "logs" / "audit_2026_12_02"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "math_corpus_archive_results.json"

    all_corpora = []
    for name, path in CORPORA:
        raw = path.read_bytes()
        # Bound runtime on multi-MB shards? Let's check size of micromodel_calc_l4_shard0 first:
        # if > 300 KB, evaluate exact full file if <= 350 KB, else check below.
        res = evaluate_corpus(name, raw, str(path.relative_to(REPO)))
        all_corpora.append(res)
        print(f"=== {name} (raw={len(raw):,} B, sha={res['raw_sha256'][:12]}) ===", flush=True)
        for r in res["runs"]:
            print(
                f"  {r['codec']:22s} | {r['total_archive_bytes']:8,d} B | "
                f"{r['bpb_total']:6.3f} bpb | {r['ratio_vs_raw']:6.3f}x | "
                f"enc={r['encode_s']:5.2f}s dec={r['decode_s']:5.2f}s | sha_ok={r['sha256_verified']}",
                flush=True,
            )

    # Negative control: 32,768 deterministic SHA-256 CTR bytes (incompressible)
    rnd = b"".join(hashlib.sha256(f"marc-neg-{i}".encode()).digest() for i in range(1024))
    neg_res = evaluate_corpus("random_sha256_32k_control", rnd, "synthetic:sha256_ctr_32768")
    all_corpora.append(neg_res)
    print(f"=== random_sha256_32k_control (raw={len(rnd):,} B) ===", flush=True)
    for r in neg_res["runs"]:
        print(
            f"  {r['codec']:22s} | {r['total_archive_bytes']:8,d} B | "
            f"{r['bpb_total']:6.3f} bpb | {r['ratio_vs_raw']:6.3f}x | sha_ok={r['sha256_verified']}",
            flush=True,
        )

    summary = {
        "experiment": "MARC-LOSSLESS-CORPUS-ARCHIVE-1",
        "corpora": all_corpora,
    }
    out_json.write_text(json.dumps(summary, indent=2))
    print(f"Wrote {out_json}", flush=True)


if __name__ == "__main__":
    main()
