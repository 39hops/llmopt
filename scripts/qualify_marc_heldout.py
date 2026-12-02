"""Blind held-out generalization qualification of shipped MARC v1 (PRE-REG MARC-HELDOUT-QUAL-0).

Evaluates unmodified `llmopt.archive.compress_marc` (default mode=4, order=3,
allow_passthrough=True) against `gzip -9`, `bzip2 -9`, `lzma -9`, and `zstd -19`
across 11 unseen mathematical, prose, and incompressible fixtures.

Usage:
    python3 scripts/qualify_marc_heldout.py
"""
from __future__ import annotations

import bz2
import gzip
import hashlib
import json
import lzma
import resource
import shutil
import subprocess
import sys
import time
import tracemalloc
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from llmopt.archive import (  # noqa: E402
    MODE_MATH_ATOM_PPMC,
    MODE_STRUCT_REWRITE_PPMC,
    compress_marc,
    decompress_marc,
    sha256_hex,
)

ZSTD_BIN = shutil.which("zstd") or "/opt/homebrew/bin/zstd"


def _load_lines_slice(path: Path, start: int, end: int) -> bytes:
    lines = path.read_bytes().splitlines(keepends=True)
    return b"".join(lines[start:end])


def build_heldout_fixtures() -> list[tuple[str, str, str, bytes]]:
    """Return list of (name, category, source_desc, raw_bytes)."""
    rnd_64k = b"".join(
        hashlib.sha256(f"marc-heldout-neg-{i}".encode()).digest() for i in range(2048)
    )
    return [
        (
            "ode_chains",
            "derivation_chains_jsonl",
            "data/ode_chains.jsonl",
            (REPO / "data" / "ode_chains.jsonl").read_bytes(),
        ),
        (
            "e3_battery50_txt",
            "plain_text_calculus",
            "data/e3_battery50.txt",
            (REPO / "data" / "e3_battery50.txt").read_bytes(),
        ),
        (
            "axiom_qual_roots",
            "calculus_integral_roots_jsonl",
            "data/axiom_qual_roots.jsonl",
            (REPO / "data" / "axiom_qual_roots.jsonl").read_bytes(),
        ),
        (
            "series_probe_1e",
            "power_series_jsonl",
            "data/series_probe_1e.jsonl",
            (REPO / "data" / "series_probe_1e.jsonl").read_bytes(),
        ),
        (
            "zx_farm1_held_500",
            "zx_calculus_rewrites_jsonl",
            "data/zx_farm1_held.jsonl[:500]",
            _load_lines_slice(REPO / "data" / "zx_farm1_held.jsonl", 0, 500),
        ),
        (
            "lean_certs_held_500",
            "lean4_certificates_jsonl",
            "scratch/lean_real_corpus/parity_certs_v2.jsonl[500:1000]",
            _load_lines_slice(
                REPO / "scratch" / "lean_real_corpus" / "parity_certs_v2.jsonl",
                500,
                1000,
            ),
        ),
        (
            "engine_regret_labels",
            "non_chain_math_jsonl",
            "data/engine_regret_labels.jsonl",
            (REPO / "data" / "engine_regret_labels.jsonl").read_bytes(),
        ),
        (
            "prose_glossary_md",
            "english_prose_control",
            "GLOSSARY.md",
            (REPO / "GLOSSARY.md").read_bytes(),
        ),
        (
            "prose_reproduce_md",
            "english_prose_control",
            "docs/REPRODUCE.md",
            (REPO / "docs" / "REPRODUCE.md").read_bytes(),
        ),
        (
            "incomp_atlas_npz",
            "incompressible_precompressed_control",
            "data/anim/atlas.npz",
            (REPO / "data" / "anim" / "atlas.npz").read_bytes(),
        ),
        (
            "incomp_sha256_64k",
            "incompressible_pseudorandom_control",
            "synthetic:marc-heldout-neg-0..2047 (65,536 B)",
            rnd_64k,
        ),
    ]


def _mb_s(n_bytes: int, elapsed_s: float) -> float:
    if elapsed_s <= 0:
        return 0.0
    return round((n_bytes / (1024.0 * 1024.0)) / elapsed_s, 3)


def _bench_external_or_stdlib(name: str, raw: bytes, comp_fn, decomp_fn) -> dict:
    t0 = time.perf_counter()
    blob = comp_fn(raw)
    enc_s = time.perf_counter() - t0

    t1 = time.perf_counter()
    dec = decomp_fn(blob)
    dec_s = time.perf_counter() - t1

    tracemalloc.start()
    _ = comp_fn(raw)
    _, enc_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    tracemalloc.start()
    _ = decomp_fn(blob)
    _, dec_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    if dec != raw:
        raise RuntimeError(f"{name}: round-trip mismatch")
    return {
        "codec": name,
        "total_archive_bytes": len(blob),
        "delta_vs_raw_bytes": len(blob) - len(raw),
        "bpb_total": round((len(blob) * 8) / max(len(raw), 1), 4),
        "ratio_vs_raw": round(len(raw) / max(len(blob), 1), 4),
        "encode_s": round(enc_s, 5),
        "decode_s": round(dec_s, 5),
        "encode_mb_s": _mb_s(len(raw), enc_s),
        "decode_mb_s": _mb_s(len(raw), dec_s),
        "encode_peak_heap_kib": round(enc_peak / 1024.0, 1),
        "decode_peak_heap_kib": round(dec_peak / 1024.0, 1),
        "sha256_verified": sha256_hex(dec) == sha256_hex(raw),
    }


def _zstd_compress(raw: bytes) -> bytes:
    proc = subprocess.run(
        [ZSTD_BIN, "-19", "-q", "-c"],
        input=raw,
        capture_output=True,
        check=True,
    )
    return proc.stdout


def _zstd_decompress(blob: bytes) -> bytes:
    proc = subprocess.run(
        [ZSTD_BIN, "-d", "-q", "-c"],
        input=blob,
        capture_output=True,
        check=True,
    )
    return proc.stdout


def _bench_marc_arm(label: str, raw: bytes, mode: int, order: int = 3) -> dict:
    t0 = time.perf_counter()
    arc, meta = compress_marc(raw, mode=mode, order=order, allow_passthrough=True)
    enc_s = time.perf_counter() - t0

    t1 = time.perf_counter()
    dec = decompress_marc(arc)
    dec_s = time.perf_counter() - t1

    tracemalloc.start()
    _, _ = compress_marc(raw, mode=mode, order=order, allow_passthrough=True)
    _, enc_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    tracemalloc.start()
    _ = decompress_marc(arc)
    _, dec_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    if dec != raw:
        raise RuntimeError(f"{label}: round-trip mismatch")
    out = dict(meta)
    out["codec"] = label
    out["effective_mode"] = meta["mode"]
    out["delta_vs_raw_bytes"] = len(arc) - len(raw)
    out["encode_s"] = round(enc_s, 5)
    out["decode_s"] = round(dec_s, 5)
    out["encode_mb_s"] = _mb_s(len(raw), enc_s)
    out["decode_mb_s"] = _mb_s(len(raw), dec_s)
    out["encode_peak_heap_kib"] = round(enc_peak / 1024.0, 1)
    out["decode_peak_heap_kib"] = round(dec_peak / 1024.0, 1)
    out["archive_sha256"] = sha256_hex(arc)
    out["sha256_verified"] = sha256_hex(dec) == sha256_hex(raw)
    return out


def main() -> None:
    out_dir = REPO / "logs" / "audit_2026_12_02_marc"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "marc_heldout_qualification.json"

    fixtures = build_heldout_fixtures()
    results = []

    for name, category, source_desc, raw in fixtures:
        raw_sha = sha256_hex(raw)
        runs = [
            _bench_external_or_stdlib("gzip_9", raw, lambda b: gzip.compress(b, 9), gzip.decompress),
            _bench_external_or_stdlib("bz2_9", raw, lambda b: bz2.compress(b, 9), bz2.decompress),
            _bench_external_or_stdlib("lzma_9", raw, lambda b: lzma.compress(b, preset=9), lzma.decompress),
            _bench_external_or_stdlib("zstd_19", raw, _zstd_compress, _zstd_decompress),
            _bench_marc_arm("marc_v1_default", raw, MODE_STRUCT_REWRITE_PPMC, 3),
            _bench_marc_arm("marc_v1_flat_ppmc", raw, MODE_MATH_ATOM_PPMC, 3),
        ]
        by_codec = {r["codec"]: r for r in runs}
        primary_codecs = ["gzip_9", "bz2_9", "lzma_9", "zstd_19", "marc_v1_default"]
        winner = min(primary_codecs, key=lambda c: by_codec[c]["total_archive_bytes"])
        row = {
            "fixture": name,
            "category": category,
            "source": source_desc,
            "raw_bytes": len(raw),
            "raw_sha256": raw_sha,
            "winner_primary": winner,
            "runs": runs,
        }
        results.append(row)
        m = by_codec["marc_v1_default"]
        print(
            f"=== {name:22s} [{category}] raw={len(raw):8,d} B | winner={winner:15s} ===",
            flush=True,
        )
        for c in primary_codecs + ["marc_v1_flat_ppmc"]:
            r = by_codec[c]
            mode_note = f" ({r['effective_mode']})" if "effective_mode" in r else ""
            print(
                f"  {c:18s}: {r['total_archive_bytes']:8,d} B ({r['bpb_total']:6.3f} bpb, "
                f"{r['ratio_vs_raw']:6.3f}x) | enc={r['encode_mb_s']:6.2f} MB/s "
                f"dec={r['decode_mb_s']:6.2f} MB/s | heap={r.get('encode_peak_heap_kib', 0):7.1f} KiB{mode_note}",
                flush=True,
            )

    # Aggregate subtotals by group
    math_names = {
        "ode_chains",
        "e3_battery50_txt",
        "axiom_qual_roots",
        "series_probe_1e",
        "zx_farm1_held_500",
        "lean_certs_held_500",
        "engine_regret_labels",
    }
    prose_names = {"prose_glossary_md", "prose_reproduce_md"}
    incomp_names = {"incomp_atlas_npz", "incomp_sha256_64k"}

    def _agg(subset: set[str]) -> dict:
        rows = [r for r in results if r["fixture"] in subset]
        raw_sum = sum(r["raw_bytes"] for r in rows)
        out_agg = {"raw_bytes": raw_sum, "codecs": {}}
        for c in ["gzip_9", "bz2_9", "lzma_9", "zstd_19", "marc_v1_default", "marc_v1_flat_ppmc"]:
            tot = sum(
                next(x["total_archive_bytes"] for x in r["runs"] if x["codec"] == c)
                for r in rows
            )
            out_agg["codecs"][c] = {
                "total_archive_bytes": tot,
                "bpb_total": round((tot * 8) / max(raw_sum, 1), 4),
                "ratio_vs_raw": round(raw_sum / max(tot, 1), 4),
            }
        return out_agg

    rss_bytes = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # On macOS ru_maxrss is in bytes; on Linux KiB.
    rss_mib = round(rss_bytes / (1024.0 * 1024.0), 2) if sys.platform == "darwin" else round(rss_bytes / 1024.0, 2)

    summary = {
        "experiment": "MARC-HELDOUT-QUAL-0",
        "prereg_commit": "b0570dd6",
        "marc_source_commit": "e2e2de9717ce2b34cafdc2c525d80fe581897aa5",
        "zstd_binary": ZSTD_BIN,
        "process_peak_rss_mib": rss_mib,
        "aggregates": {
            "unseen_math_7_corpora": _agg(math_names),
            "english_prose_2_controls": _agg(prose_names),
            "incompressible_2_controls": _agg(incomp_names),
            "all_11_fixtures": _agg(math_names | prose_names | incomp_names),
        },
        "fixtures": results,
    }
    out_json.write_text(json.dumps(summary, indent=2))
    print("\n=== AGGREGATES ===", flush=True)
    for k, v in summary["aggregates"].items():
        print(f"  [{k}] raw={v['raw_bytes']:,} B", flush=True)
        for c, cv in v["codecs"].items():
            print(
                f"    {c:18s}: {cv['total_archive_bytes']:9,d} B | {cv['bpb_total']:6.3f} bpb | {cv['ratio_vs_raw']:6.3f}x",
                flush=True,
            )
    print(f"\nProcess peak RSS: {rss_mib} MiB | Wrote {out_json}", flush=True)


if __name__ == "__main__":
    main()
