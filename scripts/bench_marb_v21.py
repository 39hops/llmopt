"""MARB v2.1 shared-dictionary, block-size, random-access, and >4 GiB streaming benchmark.

Evaluates the frozen 8-corpus benchmark panel sealed in PRE-REG MARB-V21-SHARED-DICT-0:
  1. lean_certs_held_500_v3  (parity_certs_v2.jsonl[2000:2500])
  2. parity_certs_v2_full    (parity_certs_v2.jsonl, 5.55 MB, 21,914 rows)
  3. zx_farm1_multi_mb       (data/zx_farm1.jsonl[:2499768], 2.50 MB)
  4. magic_labels_all_rf     (data/magic_labels_all_rf.jsonl, 1.23 MB)
  5. multi_math_stream_10mb  (10.55 MB heterogeneous multi-schema stream)
  6. prose_docs_bundle       (docs/THEORY.md + docs/FINDINGS.md)
  7. numerical_morph_npz     (data/anim/morph.npz)
  8. incomp_sha256_1mib      (1.00 MiB deterministic SHA-256 high-entropy control)

Compares gzip -9, bzip2 -9, lzma -9, zstd -19, MARC v1, MARC v2, MARB v1, and MARB v2.1
ablations (none, atoms, prefix, block0, global; zero-init vs warm PPM-C; depth-1 dedup;
block sizes 64/256/512/1024 KiB; t=1 vs t=8 byte determinism; disk-backed MarbRandomReader
cold vs warm block I/O; and 4.25 GiB uint64_t streaming round-trip verification).
"""
from __future__ import annotations

import bz2
import gzip
import hashlib
import json
import lzma
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

REPO = Path(__file__).resolve().parents[1]
AXIOM_MARC = Path(
    os.environ.get("AXIOM_MARC_BIN", str(REPO.parent / "axiom" / "build-rel" / "axiom-marc"))
)
ZSTD_BIN = shutil.which("zstd")
OUT_JSON = REPO / "logs" / "research_2026_12_03" / "marb_v21_bench.json"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def build_frozen_corpora() -> dict[str, tuple[bytes, str]]:
    corpora: dict[str, tuple[bytes, str]] = {}

    parity_path = REPO / "scratch" / "lean_real_corpus" / "parity_certs_v2.jsonl"
    parity_full = parity_path.read_bytes()
    parity_lines = parity_full.splitlines(keepends=True)

    corpora["lean_certs_held_500_v3"] = (
        b"".join(parity_lines[2000:2500]),
        "scratch/lean_real_corpus/parity_certs_v2.jsonl[2000:2500]",
    )
    corpora["parity_certs_v2_full"] = (
        parity_full,
        "scratch/lean_real_corpus/parity_certs_v2.jsonl",
    )

    zx_path = REPO / "data" / "zx_farm1.jsonl"
    zx_raw = zx_path.read_bytes()
    nl_zx = zx_raw.rfind(b"\n", 0, 2_500_000) + 1
    zx_slice = zx_raw[:nl_zx]
    corpora["zx_farm1_multi_mb"] = (
        zx_slice,
        f"data/zx_farm1.jsonl[:{len(zx_slice)}]",
    )

    magic_rf_path = REPO / "data" / "magic_labels_all_rf.jsonl"
    corpora["magic_labels_all_rf"] = (
        magic_rf_path.read_bytes(),
        "data/magic_labels_all_rf.jsonl",
    )

    nl25 = parity_full.rfind(b"\n", 0, 2_500_000) + 1
    multi_10mb = parity_full + zx_slice + parity_full[:nl25]
    corpora["multi_math_stream_10mb"] = (
        multi_10mb,
        "concat(parity_certs_v2 + zx_farm1_slice + parity_certs_prefix)",
    )

    prose = (
        (REPO / "docs" / "THEORY.md").read_bytes()
        + b"\n"
        + (REPO / "docs" / "FINDINGS.md").read_bytes()
    )
    corpora["prose_docs_bundle"] = (prose, "docs/THEORY.md + docs/FINDINGS.md")

    morph_npz = (REPO / "data" / "anim" / "morph.npz").read_bytes()
    corpora["numerical_morph_npz"] = (morph_npz, "data/anim/morph.npz")

    incomp_1mb = b"".join(
        hashlib.sha256(f"marc-v2-incomp-{i}".encode()).digest()
        for i in range(1048576 // 32)
    )
    corpora["incomp_sha256_1mib"] = (incomp_1mb, "deterministic_sha256_blocks_1048576B")
    return corpora


def bench_std_codec(name: str, raw: bytes, iters: int = 2) -> dict:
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
        if not ZSTD_BIN:
            raise RuntimeError("zstd binary not found")
        with tempfile.TemporaryDirectory() as td:
            in_p = Path(td) / "in.bin"
            out_p = Path(td) / "out.zst"
            dec_p = Path(td) / "dec.bin"
            in_p.write_bytes(raw)
            t0 = time.perf_counter()
            for _ in range(iters):
                subprocess.run(
                    [ZSTD_BIN, "-19", "-f", "-q", str(in_p), "-o", str(out_p)],
                    check=True,
                )
            enc_s = (time.perf_counter() - t0) / iters
            comp = out_p.read_bytes()
            t1 = time.perf_counter()
            for _ in range(iters):
                subprocess.run(
                    [ZSTD_BIN, "-d", "-f", "-q", str(out_p), "-o", str(dec_p)],
                    check=True,
                )
            dec_s = (time.perf_counter() - t1) / iters
            dec = dec_p.read_bytes()
    else:
        raise ValueError(name)

    assert dec == raw, f"{name} round-trip mismatch"
    mib = len(raw) / (1024.0 * 1024.0)
    return {
        "codec": name,
        "archive_bytes": len(comp),
        "bpb_total": round((len(comp) * 8.0) / max(len(raw), 1), 6),
        "ratio_vs_raw": round(len(raw) / max(len(comp), 1), 4),
        "encode_mb_s": round(mib / max(enc_s, 1e-9), 3),
        "decode_mb_s": round(mib / max(dec_s, 1e-9), 3),
        "sha256_verified": True,
    }


def run_axiom_marc_bench(in_path: Path, extra_args: list[str], iters: int = 3) -> dict:
    proc = subprocess.run(
        [str(AXIOM_MARC), "bench", str(in_path), *extra_args, "--iters", str(iters)],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout.strip())


def run_disk_random_reader_check(in_path: Path, extra_args: list[str]) -> dict:
    with tempfile.TemporaryDirectory() as td:
        marb_path = Path(td) / "test.marb"
        cproc = subprocess.run(
            [str(AXIOM_MARC), "compress", str(in_path), str(marb_path), *extra_args],
            capture_output=True,
            text=True,
            check=True,
        )
        cmeta = json.loads(cproc.stdout.strip())
        mid_blk = max(0, (int(cmeta["blocks"]) // 2))
        rproc = subprocess.run(
            [str(AXIOM_MARC), "read-block", str(marb_path), str(mid_blk), "--iters", "10"],
            capture_output=True,
            text=True,
            check=True,
        )
        rmeta = json.loads(rproc.stdout.strip())
        rmeta["archive_bytes"] = cmeta["archive_bytes"]
        rmeta["shared_dict_bytes"] = cmeta["shared_dict_bytes"]
        rmeta["index_bytes"] = cmeta["index_bytes"]
        return rmeta


def main() -> int:
    t0 = time.perf_counter()
    if not AXIOM_MARC.exists():
        raise FileNotFoundError(f"Missing axiom-marc binary at {AXIOM_MARC}")

    corpora = build_frozen_corpora()
    panel_results: dict[str, dict] = {}

    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        corpus_paths: dict[str, Path] = {}
        for cname, (raw, _) in corpora.items():
            p = tdir / f"{cname}.bin"
            p.write_bytes(raw)
            corpus_paths[cname] = p

        # 1. Full 8-corpus comparison across standard baselines + MARC v1/v2 + MARB v1 + MARB v2.1 modes
        for cname, (raw, desc) in corpora.items():
            p = corpus_paths[cname]
            iters = 1 if len(raw) >= 5_000_000 else 3
            entry: dict = {
                "source": desc,
                "raw_bytes": len(raw),
                "raw_sha256": sha256_bytes(raw),
                "codecs": {},
            }
            for sc in ("gzip -9", "bzip2 -9", "lzma -9", "zstd -19"):
                entry["codecs"][sc] = bench_std_codec(sc, raw, iters=1 if len(raw) >= 5_000_000 else 2)

            entry["codecs"]["MARC_v1_mode4"] = run_axiom_marc_bench(p, ["--mode", "4"], iters=iters)
            entry["codecs"]["MARC_v2_mode5"] = run_axiom_marc_bench(p, ["--mode", "5"], iters=iters)
            entry["codecs"]["MARB_v1_256k_t8"] = run_axiom_marc_bench(
                p, ["--stream-v1", "--block-kib", "256", "--threads", "8"], iters=2
            )
            entry["codecs"]["MARB_v21_atoms_256k_t8"] = run_axiom_marc_bench(
                p, ["--stream", "--dict-mode", "atoms", "--block-kib", "256", "--threads", "8"], iters=2
            )
            entry["codecs"]["MARB_v21_prefix_256k_t8"] = run_axiom_marc_bench(
                p, ["--stream", "--dict-mode", "prefix", "--block-kib", "256", "--threads", "8"], iters=2
            )
            entry["codecs"]["MARB_v21_block0_256k_t8"] = run_axiom_marc_bench(
                p, ["--stream", "--dict-mode", "block0", "--block-kib", "256", "--threads", "8"], iters=2
            )
            entry["codecs"]["MARB_v21_global_256k_t8"] = run_axiom_marc_bench(
                p, ["--stream", "--dict-mode", "global", "--block-kib", "256", "--threads", "8"], iters=2
            )
            panel_results[cname] = entry

        # 2. Detailed dictionary + coder-warmup + block-size + thread-determinism ablation on parity_certs_v2_full
        parity_p = corpus_paths["parity_certs_v2_full"]
        parity_ablations: dict[str, dict] = {}
        ablation_specs = [
            ("v1_256k_t1", ["--stream-v1", "--block-kib", "256", "--threads", "1"]),
            ("v1_256k_t8", ["--stream-v1", "--block-kib", "256", "--threads", "8"]),
            ("v21_none_256k_t8", ["--stream", "--dict-mode", "none", "--no-dedup", "--block-kib", "256", "--threads", "8"]),
            ("v21_atoms_cold_256k_t8", ["--stream", "--dict-mode", "atoms", "--no-warm-ppmc", "--no-dedup", "--block-kib", "256", "--threads", "8"]),
            ("v21_atoms_warm_256k_t8", ["--stream", "--dict-mode", "atoms", "--no-dedup", "--block-kib", "256", "--threads", "8"]),
            ("v21_prefix_cold_256k_t8", ["--stream", "--dict-mode", "prefix", "--no-warm-ppmc", "--no-dedup", "--block-kib", "256", "--threads", "8"]),
            ("v21_prefix_warm_256k_t8", ["--stream", "--dict-mode", "prefix", "--no-dedup", "--block-kib", "256", "--threads", "8"]),
            ("v21_block0_cold_256k_t8", ["--stream", "--dict-mode", "block0", "--no-warm-ppmc", "--no-dedup", "--block-kib", "256", "--threads", "8"]),
            ("v21_block0_warm_256k_t8", ["--stream", "--dict-mode", "block0", "--no-dedup", "--block-kib", "256", "--threads", "8"]),
            ("v21_global_warm_256k_t8", ["--stream", "--dict-mode", "global", "--no-dedup", "--block-kib", "256", "--threads", "8"]),
        ]
        for label, args in ablation_specs:
            parity_ablations[label] = run_axiom_marc_bench(parity_p, args, iters=3)

        # Block-size sweep (64, 256, 512, 1024 KiB) + t=1 vs t=8 byte determinism check
        block_size_sweep: dict[str, dict] = {}
        determinism_checks: dict[str, bool] = {}
        for dm in ("atoms", "prefix", "block0", "global"):
            block_size_sweep[dm] = {}
            for bk in (64, 256, 512, 1024):
                r_t1 = run_axiom_marc_bench(
                    parity_p,
                    ["--stream", "--dict-mode", dm, "--block-kib", str(bk), "--threads", "1"],
                    iters=1,
                )
                r_t8 = run_axiom_marc_bench(
                    parity_p,
                    ["--stream", "--dict-mode", dm, "--block-kib", str(bk), "--threads", "8"],
                    iters=3,
                )
                det_ok = r_t1["archive_sha256"] == r_t8["archive_sha256"]
                determinism_checks[f"{dm}_{bk}k_t1_eq_t8"] = det_ok
                assert det_ok, f"Non-deterministic archive for {dm} {bk}k"
                block_size_sweep[dm][f"{bk}KiB"] = {
                    "t1_encode_mb_s": r_t1["encode_mb_s"],
                    "t1_decode_mb_s": r_t1["decode_mb_s"],
                    "t8": r_t8,
                    "t1_t8_byte_identical": det_ok,
                }

        # 3. Depth-1 exact-block dedup ablation on multi_math_stream_10mb
        m10_p = corpus_paths["multi_math_stream_10mb"]
        dedup_ablation = {
            "global_256k_no_dedup": run_axiom_marc_bench(
                m10_p, ["--stream", "--dict-mode", "global", "--no-dedup", "--block-kib", "256", "--threads", "8"], iters=2
            ),
            "global_256k_with_dedup": run_axiom_marc_bench(
                m10_p, ["--stream", "--dict-mode", "global", "--block-kib", "256", "--threads", "8"], iters=2
            ),
        }

        # 4. Disk-backed std::ifstream MarbRandomReader cold vs warm lookup check
        random_reader_checks = {
            dm: run_disk_random_reader_check(
                parity_p, ["--stream", "--dict-mode", dm, "--block-kib", "256", "--threads", "8"]
            )
            for dm in ("none", "atoms", "prefix", "block0", "global")
        }

        # 5. True > 4 GiB (4.25 GiB = 4,563,402,752 B) uint64_t streaming + random-access verification
        gt4g_marb = tdir / "gt4g_verify.marb"
        gt4g_proc = subprocess.run(
            [str(AXIOM_MARC), "verify-gt4g", str(gt4g_marb), "--bytes", "4563402752", "--threads", "8"],
            capture_output=True,
            text=True,
            check=True,
        )
        gt4g_result = json.loads(gt4g_proc.stdout.strip())

    summary = {
        "experiment": "MARB-V21-SHARED-DICT-0",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "all_thread_determinism_passed": all(determinism_checks.values()),
        "determinism_checks": determinism_checks,
        "parity_certs_v2_ablations_256k": parity_ablations,
        "parity_certs_v2_block_size_sweep": block_size_sweep,
        "multi_math_10mb_dedup_ablation": dedup_ablation,
        "disk_random_reader_256k": random_reader_checks,
        "gt4g_streaming_verification": gt4g_result,
        "frozen_8_corpus_panel": panel_results,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(summary, indent=2) + "\n")
    print(
        json.dumps(
            {
                "elapsed_sec": summary["elapsed_sec"],
                "all_determinism_ok": summary["all_thread_determinism_passed"],
                "gt4g_verified": gt4g_result["verified_gt4g"],
                "parity_v1_256k": parity_ablations["v1_256k_t8"]["archive_bytes"],
                "parity_v21_atoms_256k": parity_ablations["v21_atoms_warm_256k_t8"]["archive_bytes"],
                "parity_v21_block0_256k": parity_ablations["v21_block0_warm_256k_t8"]["archive_bytes"],
                "parity_v21_block0_1024k": block_size_sweep["block0"]["1024KiB"]["t8"]["archive_bytes"],
                "m10_no_dedup": dedup_ablation["global_256k_no_dedup"]["archive_bytes"],
                "m10_with_dedup": dedup_ablation["global_256k_with_dedup"]["archive_bytes"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
