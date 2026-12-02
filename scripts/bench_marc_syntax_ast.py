"""Pre-registered experiment MARC-SYNTAX-AST-0: evaluate lossless cross-grammar
Lean certificate projection + multi-row cell-history dictionary (`MODE_SYNTAX_REWRITE_PPMC = 5`)
against MARC v1 Mode 4, MARC v1 Mode 3, `gzip -9`, `bzip2 -9`, `lzma -9`, and `zstd -19`.

Usage:
    python3 scripts/bench_marc_syntax_ast.py
"""
from __future__ import annotations

import bz2
import gzip
import json
import lzma
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from llmopt.archive import (  # noqa: E402
    MODE_MATH_ATOM_PPMC,
    MODE_STRUCT_REWRITE_PPMC,
    MODE_SYNTAX_REWRITE_PPMC,
    compress_marc,
    decompress_marc,
    sha256_hex,
)

ZSTD_BIN = shutil.which("zstd") or "/opt/homebrew/bin/zstd"


def _zstd19(raw: bytes) -> bytes:
    return subprocess.run(
        [ZSTD_BIN, "-19", "-q", "-c"], input=raw, capture_output=True, check=True
    ).stdout


def _eval_corpus(name: str, raw: bytes, source: str) -> dict:
    raw_sha = sha256_hex(raw)

    baselines = {}
    for bname, fn, dfn in [
        ("gzip_9", lambda b: gzip.compress(b, 9), gzip.decompress),
        ("bz2_9", lambda b: bz2.compress(b, 9), bz2.decompress),
        ("lzma_9", lambda b: lzma.compress(b, preset=9), lzma.decompress),
        (
            "zstd_19",
            _zstd19,
            lambda b: subprocess.run(
                [ZSTD_BIN, "-d", "-q", "-c"], input=b, capture_output=True, check=True
            ).stdout,
        ),
    ]:
        t0 = time.perf_counter()
        arc = fn(raw)
        enc_s = time.perf_counter() - t0
        t1 = time.perf_counter()
        dec = dfn(arc)
        dec_s = time.perf_counter() - t1
        if dec != raw:
            raise RuntimeError(f"{bname} round-trip mismatch on {name}")
        baselines[bname] = {
            "total_archive_bytes": len(arc),
            "bpb_total": round(len(arc) * 8 / max(len(raw), 1), 4),
            "ratio_vs_raw": round(len(raw) / max(len(arc), 1), 4),
            "encode_s": round(enc_s, 5),
            "decode_s": round(dec_s, 5),
        }

    marc_arms = {}
    for mname, mode in [
        ("marc_v1_flat_ppmc_m3", MODE_MATH_ATOM_PPMC),
        ("marc_v1_struct_ppmc_m4", MODE_STRUCT_REWRITE_PPMC),
        ("marc_v2_syntax_ppmc_m5", MODE_SYNTAX_REWRITE_PPMC),
    ]:
        t0 = time.perf_counter()
        arc, meta = compress_marc(raw, mode=mode, order=3, allow_passthrough=True)
        enc_s = time.perf_counter() - t0
        t1 = time.perf_counter()
        dec = decompress_marc(arc)
        dec_s = time.perf_counter() - t1
        if dec != raw or sha256_hex(dec) != raw_sha:
            raise RuntimeError(f"{mname} round-trip SHA mismatch on {name}")
        entry = dict(meta)
        entry["encode_s"] = round(enc_s, 5)
        entry["decode_s"] = round(dec_s, 5)
        entry["archive_sha256"] = sha256_hex(arc)
        entry["sha256_verified"] = True
        marc_arms[mname] = entry

    all_sizes = {k: v["total_archive_bytes"] for k, v in baselines.items()}
    for k, v in marc_arms.items():
        all_sizes[k] = v["total_archive_bytes"]
    winner = min(all_sizes, key=all_sizes.get)

    print(f"=== {name} (raw={len(raw):,} B, sha={raw_sha[:12]}) | winner={winner} ===", flush=True)
    for k, sz in sorted(all_sizes.items(), key=lambda kv: kv[1]):
        bpb = sz * 8 / len(raw)
        ratio = len(raw) / sz
        extra = ""
        if k == "marc_v2_syntax_ppmc_m5":
            m5 = marc_arms[k]
            extra = (
                f" [hdr={m5['header_bytes']}B schema={m5['schema_bytes']}B "
                f"dict={m5['dictionary_bytes']}B payload={m5['payload_bytes']}B "
                f"stats={m5.get('syntax_stats')}]"
            )
        print(f"  {k:24s}: {sz:8,d} B | {bpb:6.3f} bpb | {ratio:6.2f}x{extra}", flush=True)

    return {
        "corpus": name,
        "source": source,
        "raw_bytes": len(raw),
        "raw_sha256": raw_sha,
        "winner": winner,
        "baselines": baselines,
        "marc_arms": marc_arms,
    }


def main() -> None:
    out_dir = REPO / "logs" / "audit_2026_12_02_marc"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "marc_syntax_ast_experiment.json"

    parity_lines = (
        REPO / "scratch" / "lean_real_corpus" / "parity_certs_v2.jsonl"
    ).read_bytes().splitlines(keepends=True)

    corpora = [
        (
            "lean_certs_500",
            (REPO / "data" / "lean_certs_500.jsonl").read_bytes(),
            "data/lean_certs_500.jsonl (in-sample primary target)",
        ),
        (
            "lean_certs_held_500",
            b"".join(parity_lines[500:1000]),
            "scratch/lean_real_corpus/parity_certs_v2.jsonl[500:1000] (blind held-out)",
        ),
        (
            "lean_certs_held_next500",
            b"".join(parity_lines[1000:1500]),
            "scratch/lean_real_corpus/parity_certs_v2.jsonl[1000:1500] (2nd blind held-out slice)",
        ),
        (
            "engine_regret_labels",
            (REPO / "data" / "engine_regret_labels.jsonl").read_bytes(),
            "data/engine_regret_labels.jsonl (non-Lean JSONL control)",
        ),
        (
            "ode_chains",
            (REPO / "data" / "ode_chains.jsonl").read_bytes(),
            "data/ode_chains.jsonl (derivation chains control)",
        ),
    ]

    results = [_eval_corpus(name, raw, src) for name, raw, src in corpora]
    summary = {
        "experiment": "MARC-SYNTAX-AST-0",
        "prereg_commit": "479a9008",
        "results": results,
    }
    out_json.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nWrote {out_json}", flush=True)


if __name__ == "__main__":
    main()
