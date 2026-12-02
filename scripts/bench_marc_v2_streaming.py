"""Benchmark MARC v2 (Mode 5 + MARB v1 streaming/parallel container) against
gzip -9, bzip2 -9, lzma -9, zstd -19, and MARC v1, plus 5-rung symbolic-transition
information-theory ablations and cross-language C++/Python Mode 5 parity checks.
"""
from __future__ import annotations

import bz2
import gzip
import hashlib
import json
import lzma
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from llmopt.archive import (  # noqa: E402
    MODE_SYNTAX_REWRITE_PPMC,
    _encode_ppmc_tokens,
    compress_marc,
    decompress_marc,
)

AXIOM_MARC = Path(
    os.environ.get("AXIOM_MARC_BIN", str(REPO.parent / "axiom/build-rel/axiom-marc"))
)
ZSTD_BIN = shutil.which("zstd")
OUT_JSON = REPO / "logs/research_2026_12_02/marc_v2_streaming_bench.json"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def build_corpora() -> dict[str, tuple[bytes, str]]:
    corpora: dict[str, tuple[bytes, str]] = {}

    # 1) Unseen held-out 500-row Lean certificate slice (rows 1500..1999 of parity_certs_v2)
    parity_path = REPO / "scratch/lean_real_corpus/parity_certs_v2.jsonl"
    parity_lines = parity_path.read_bytes().splitlines(keepends=True)
    held_500 = b"".join(parity_lines[1500:2000])
    corpora["lean_certs_held_500"] = (
        held_500,
        "scratch/lean_real_corpus/parity_certs_v2.jsonl[1500:2000]",
    )

    # 2) Full 5.55 MB 21,914-row Lean certificate corpus
    parity_full = parity_path.read_bytes()
    corpora["parity_certs_v2_full_5p5mb"] = (
        parity_full,
        "scratch/lean_real_corpus/parity_certs_v2.jsonl",
    )

    # 3) Full 2.08 MB ZX-calculus derivation farm corpus (find first existing zx/step jsonl)
    zx_candidates = [
        REPO / "data/zx_farm1.jsonl",
        REPO / "logs/zx_farm1.jsonl",
        REPO / "data/gen8_diet.jsonl",
        REPO / "data/merged_diet.jsonl",
    ]
    traj_bytes = b""
    traj_desc = ""
    for cand in zx_candidates:
        if cand.exists() and cand.stat().st_size >= 500_000:
            raw_c = cand.read_bytes()
            # Cap at ~2.5 MB if huge so all codecs run swiftly
            if len(raw_c) > 2_600_000:
                nl = raw_c.rfind(b"\n", 0, 2_500_000)
                raw_c = raw_c[: nl + 1]
                traj_desc = f"{cand.relative_to(REPO)}[:{len(raw_c)}]"
            else:
                traj_desc = str(cand.relative_to(REPO))
            traj_bytes = raw_c
            break
    if not traj_bytes:
        # Deterministic fallback from parity_certs_v2 stripped to {id, lhs, rhs}
        rows_stripped = []
        for ln in parity_lines[:8000]:
            obj = json.loads(ln)
            rows_stripped.append(
                json.dumps({"id": obj["id"], "lhs": obj["lhs"], "rhs": obj["rhs"]}).encode()
                + b"\n"
            )
        traj_bytes = b"".join(rows_stripped)
        traj_desc = "derived_algebraic_pairs_8000"
    corpora["math_trajectories_multi_mb"] = (traj_bytes, traj_desc)

    # 4) ~10 MB multi-corpus mathematical stream (concatenation of parity_full + traj_bytes + parity_full[:2.5MB])
    nl25 = parity_full.rfind(b"\n", 0, 2_500_000) + 1
    multi_10mb = parity_full + traj_bytes + parity_full[:nl25]
    corpora["multi_math_stream_10mb"] = (
        multi_10mb,
        "concat(parity_certs_v2 + math_trajectories + parity_certs_prefix)",
    )

    # 5) Prose control (THEORY.md + FINDINGS.md)
    prose = (REPO / "docs/THEORY.md").read_bytes() + b"\n" + (REPO / "docs/FINDINGS.md").read_bytes()
    corpora["prose_theory_findings"] = (prose, "docs/THEORY.md + docs/FINDINGS.md")

    # 6) 1.00 MiB high-entropy incompressible SHA-256 stream
    blocks = [
        hashlib.sha256(f"marc-v2-incomp-{i}".encode()).digest()
        for i in range(1048576 // 32)
    ]
    incomp_1mb = b"".join(blocks)
    corpora["incomp_sha256_1mib"] = (incomp_1mb, "deterministic_sha256_blocks_1048576B")

    return corpora


def bench_std_codec(name: str, raw: bytes, iters: int = 1) -> dict:
    if name == "gzip -9":
        t0 = time.perf_counter()
        comp = b""
        for _ in range(iters):
            comp = gzip.compress(raw, compresslevel=9, mtime=0)
        enc_s = (time.perf_counter() - t0) / iters
        t1 = time.perf_counter()
        dec = b""
        for _ in range(iters):
            dec = gzip.decompress(comp)
        dec_s = (time.perf_counter() - t1) / iters
    elif name == "bzip2 -9":
        t0 = time.perf_counter()
        comp = b""
        for _ in range(iters):
            comp = bz2.compress(raw, compresslevel=9)
        enc_s = (time.perf_counter() - t0) / iters
        t1 = time.perf_counter()
        dec = b""
        for _ in range(iters):
            dec = bz2.decompress(comp)
        dec_s = (time.perf_counter() - t1) / iters
    elif name == "lzma -9":
        t0 = time.perf_counter()
        comp = b""
        for _ in range(iters):
            comp = lzma.compress(raw, preset=9)
        enc_s = (time.perf_counter() - t0) / iters
        t1 = time.perf_counter()
        dec = b""
        for _ in range(iters):
            dec = lzma.decompress(comp)
        dec_s = (time.perf_counter() - t1) / iters
    elif name == "zstd -19":
        assert ZSTD_BIN is not None
        with tempfile.TemporaryDirectory() as td:
            inp = Path(td) / "in.bin"
            outp = Path(td) / "out.zst"
            decp = Path(td) / "dec.bin"
            inp.write_bytes(raw)
            t0 = time.perf_counter()
            for _ in range(iters):
                subprocess.run(
                    [ZSTD_BIN, "-19", "-q", "-f", str(inp), "-o", str(outp)],
                    check=True,
                )
            enc_s = (time.perf_counter() - t0) / iters
            comp = outp.read_bytes()
            t1 = time.perf_counter()
            for _ in range(iters):
                subprocess.run(
                    [ZSTD_BIN, "-d", "-q", "-f", str(outp), "-o", str(decp)],
                    check=True,
                )
            dec_s = (time.perf_counter() - t1) / iters
            dec = decp.read_bytes()
    else:
        raise ValueError(name)

    assert dec == raw, f"Round-trip mismatch for {name}"
    mib = len(raw) / (1024.0 * 1024.0)
    return {
        "archive_bytes": len(comp),
        "bpb": round(len(comp) * 8.0 / max(len(raw), 1), 4),
        "ratio": round(len(raw) / max(len(comp), 1), 3),
        "encode_s": round(enc_s, 5),
        "decode_s": round(dec_s, 5),
        "encode_mb_s": round(mib / max(enc_s, 1e-9), 2),
        "decode_mb_s": round(mib / max(dec_s, 1e-9), 2),
    }


def bench_axiom_marc(raw: bytes, extra_args: list[str], iters: int = 2) -> dict:
    with tempfile.TemporaryDirectory() as td:
        inp = Path(td) / "in.bin"
        inp.write_bytes(raw)
        cmd = [str(AXIOM_MARC), "bench", str(inp), "--iters", str(iters)] + extra_args
        p = subprocess.run(cmd, capture_output=True, text=True, check=True)
        info = json.loads(p.stdout.strip())
        assert info["sha256_verified"] is True
        assert info["raw_sha256"] == sha256_bytes(raw)
        return {
            "container": info["container"],
            "mode": info["mode"],
            "archive_bytes": info["archive_bytes"],
            "bpb": round(info["bpb_total"], 4),
            "ratio": round(info["ratio_vs_raw"], 3),
            "blocks": info.get("blocks", 1),
            "passthrough_blocks": info.get("passthrough_blocks", 0),
            "encode_s": round(info["encode_s"], 5),
            "decode_s": round(info["decode_s"], 5),
            "encode_mb_s": round(info["encode_mb_s"], 2),
            "decode_mb_s": round(info["decode_mb_s"], 2),
            "peak_rss_mib": round(info["peak_rss_mib"], 2),
        }


def run_ablation_ladder(name: str, raw: bytes) -> dict:
    """Measure the 5-rung symbolic-transition entropy reduction ladder."""
    rungs = {}
    # Rung 0: Mode 1 Static Byte Order-0
    rungs["rung0_static_byte_o0"] = bench_axiom_marc(
        raw, ["--mode", "1", "--no-passthrough"], iters=1
    )
    # Rung 1: Raw Byte PPM-C o3 (vocab=256, zero mined atoms — measured via exact integer coder on small slice)
    if len(raw) <= 100_000:
        payload_b, ideal_bits = _encode_ppmc_tokens(list(raw), 256, 3)
        tot_b = 14 + 2 + len(payload_b)
        rungs["rung1_raw_byte_ppmc_o3"] = {
            "archive_bytes": tot_b,
            "bpb": round(tot_b * 8.0 / len(raw), 4),
            "ratio": round(len(raw) / tot_b, 3),
            "theoretical_bpb": round(ideal_bits / len(raw), 4),
        }
    # Rung 2: Mode 3 Bijective Math-Atom Lexicon + PPM-C o3
    rungs["rung2_math_atom_ppmc_o3"] = bench_axiom_marc(
        raw, ["--mode", "3", "--order", "3", "--no-passthrough"], iters=1
    )
    # Rung 3: Mode 4 JSONL Template + Local Adjacency Rewrite Conservation
    rungs["rung3_jsonl_local_rewrite_mode4"] = bench_axiom_marc(
        raw, ["--mode", "4", "--order", "3", "--no-passthrough"], iters=1
    )
    # Rung 4: Mode 5 Cross-Grammar Homomorphism + Multi-Row History + 64 KiB Subtree Dict
    rungs["rung4_homomorphism_and_64k_subtree_mode5"] = bench_axiom_marc(
        raw, ["--mode", "5", "--order", "3", "--no-passthrough"], iters=1
    )
    return rungs


def verify_cross_language_mode5(sample: bytes) -> dict:
    py_arc, py_meta = compress_marc(sample, mode=MODE_SYNTAX_REWRITE_PPMC, order=3)
    with tempfile.TemporaryDirectory() as td:
        py_arc_p = Path(td) / "py.marc"
        cpp_dec_p = Path(td) / "cpp_dec.bin"
        in_p = Path(td) / "in.bin"
        cpp_arc_p = Path(td) / "cpp.marc"
        py_arc_p.write_bytes(py_arc)
        in_p.write_bytes(sample)

        # 1) Python Mode 5 -> C++ decompress
        subprocess.run(
            [str(AXIOM_MARC), "decompress", str(py_arc_p), str(cpp_dec_p)],
            check=True,
            capture_output=True,
        )
        assert cpp_dec_p.read_bytes() == sample

        # 2) C++ Mode 5 (including 0x06 long-distance subtrees) -> Python decompress
        subprocess.run(
            [str(AXIOM_MARC), "compress", str(in_p), str(cpp_arc_p), "--mode", "5"],
            check=True,
            capture_output=True,
        )
        cpp_arc = cpp_arc_p.read_bytes()
        py_dec = decompress_marc(cpp_arc)
        assert py_dec == sample

    return {
        "python_to_cpp_verified": True,
        "cpp_to_python_verified": True,
        "sample_raw_bytes": len(sample),
        "python_mode5_bytes": len(py_arc),
        "cpp_mode5_with_long_subtrees_bytes": len(cpp_arc),
    }


def main() -> None:
    t0 = time.perf_counter()
    assert AXIOM_MARC.exists(), f"Missing binary: {AXIOM_MARC}"
    corpora = build_corpora()

    cross_lang = verify_cross_language_mode5(corpora["lean_certs_held_500"][0])
    print("Cross-language Mode 5 parity verified:", cross_lang, flush=True)

    bench_results = {}
    for cname, (raw, desc) in corpora.items():
        iters = 3 if len(raw) < 500_000 else 1
        print(f"Benchmarking {cname} ({len(raw):,} B)...", flush=True)
        entry: dict = {
            "source": desc,
            "raw_bytes": len(raw),
            "raw_sha256": sha256_bytes(raw),
            "codecs": {},
        }
        for std_c in ("gzip -9", "bzip2 -9", "lzma -9", "zstd -19"):
            if std_c == "zstd -19" and ZSTD_BIN is None:
                continue
            entry["codecs"][std_c] = bench_std_codec(std_c, raw, iters=1)

        # Single-frame MARC v1 (Mode 4) and Mode 5 (skip single-frame > 6 MB if desired? No, 10 MB fits easily, lets compare!)
        entry["codecs"]["marc_v1_mode4_single"] = bench_axiom_marc(
            raw, ["--mode", "4", "--order", "3"], iters=iters
        )
        entry["codecs"]["marc_v2_mode5_single"] = bench_axiom_marc(
            raw, ["--mode", "5", "--order", "3"], iters=iters
        )
        # MARB v1 streaming (256 KiB blocks, 1 thread vs 8 threads)
        entry["codecs"]["marb_v1_stream_256k_t1"] = bench_axiom_marc(
            raw,
            ["--stream", "--mode", "5", "--order", "3", "--block-kib", "256", "--threads", "1"],
            iters=iters,
        )
        entry["codecs"]["marb_v1_stream_256k_t8"] = bench_axiom_marc(
            raw,
            ["--stream", "--mode", "5", "--order", "3", "--block-kib", "256", "--threads", "8"],
            iters=iters,
        )
        # On incompressible 1 MiB, explicitly contrast fast-bailout ON vs OFF!
        if "incomp" in cname:
            entry["codecs"]["marb_v1_no_fast_bailout_control"] = bench_axiom_marc(
                raw,
                [
                    "--stream",
                    "--mode",
                    "5",
                    "--order",
                    "3",
                    "--block-kib",
                    "256",
                    "--threads",
                    "1",
                    "--no-fast-bailout",
                ],
                iters=1,
            )

        bench_results[cname] = entry
        c = entry["codecs"]
        print(
            f"  {cname}: raw={len(raw):,} | zstd19={c.get('zstd -19',{}).get('archive_bytes')} "
            f"| lzma9={c['lzma -9']['archive_bytes']} | marc_m4={c['marc_v1_mode4_single']['archive_bytes']} "
            f"| marc_m5={c['marc_v2_mode5_single']['archive_bytes']} "
            f"| marb_t8={c['marb_v1_stream_256k_t8']['archive_bytes']} "
            f"({c['marb_v1_stream_256k_t8']['encode_mb_s']} MB/s enc, "
            f"{c['marb_v1_stream_256k_t8']['peak_rss_mib']} MiB RSS)",
            flush=True,
        )

    # 5-rung symbolic-transition ablation on held-out Lean certs + math trajectories slice
    traj_slice_raw = corpora["math_trajectories_multi_mb"][0]
    nl80 = traj_slice_raw.rfind(b"\n", 0, min(len(traj_slice_raw), 85_000)) + 1
    traj_80k = traj_slice_raw[:nl80] if nl80 > 0 else traj_slice_raw[:80_000]

    ablations = {
        "lean_certs_held_500": run_ablation_ladder(
            "lean_certs_held_500", corpora["lean_certs_held_500"][0]
        ),
        "math_trajectories_80kb_slice": run_ablation_ladder(
            "math_trajectories_80kb_slice", traj_80k
        ),
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    out_doc = {
        "experiment": "MARC-V2-STREAMING-0",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "cross_language_mode5_interop": cross_lang,
        "corpora_benchmarks": bench_results,
        "symbolic_transition_ablations": ablations,
    }
    OUT_JSON.write_text(json.dumps(out_doc, indent=2) + "\n")
    print(f"Wrote {OUT_JSON.relative_to(REPO)} in {out_doc['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
