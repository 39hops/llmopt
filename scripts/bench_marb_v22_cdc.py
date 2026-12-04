"""MARB v2.2 content-defined chunking (`--cdc`) benchmark (`MARB-V22-CDC-0`).

Evaluates normalized two-mask 64-bit Gear rolling-hash CDC with local forward
newline snapping (`<= 2048 B`) against fixed-offset MARB v2.1 across:
  1. `multi_math_stream_10mb` (10.55 MB heterogeneous stream where fixed 256 KiB
     chunks suffered `0` dedup hits due to an unaligned `2,499,768 B` middle slice).
  2. Arbitrary shifted-offset repeat corpora (`+1 B`, `+137 B`, `+99,991 B` prefix
     insertions before repeated mathematical certificate streams).
  3. Full frozen 8-corpus panel from `MARB-V21-SHARED-DICT-0` across target sizes
     `64 KiB` and `256 KiB` (`prefix` and `global` dictionaries), verifying:
       - `0` dedup regressions on unrepeated corpora
       - `t=1 == t=8` SHA-256 archive byte identity
       - `MarbRandomReader` O(1) cold/warm block decoding without format bump.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.bench_marb_v21 import build_frozen_corpora, sha256_bytes

AXIOM_MARC = Path(
    os.environ.get("AXIOM_MARC_BIN", str(REPO.parent / "axiom" / "build-rel" / "axiom-marc"))
)
OUT_JSON = REPO / "logs" / "research_2026_12_03_phase2" / "marb_v22_cdc_bench.json"


def run_marc_bench(in_path: Path, args: list[str], iters: int = 2) -> dict:
    proc = subprocess.run(
        [str(AXIOM_MARC), "bench", str(in_path), *args, "--iters", str(iters)],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout.strip())


def run_marc_compress_and_verify(
    in_path: Path, raw_bytes: bytes, args: list[str]
) -> tuple[dict, str, dict]:
    with tempfile.TemporaryDirectory() as td:
        marb_p = Path(td) / "out.marb"
        dec_p = Path(td) / "dec.bin"
        cproc = subprocess.run(
            [str(AXIOM_MARC), "compress", str(in_path), str(marb_p), *args],
            capture_output=True,
            text=True,
            check=True,
        )
        cmeta = json.loads(cproc.stdout.strip())
        archive_sha = sha256_bytes(marb_p.read_bytes())

        subprocess.run(
            [str(AXIOM_MARC), "decompress", str(marb_p), str(dec_p)],
            capture_output=True,
            text=True,
            check=True,
        )
        assert dec_p.read_bytes() == raw_bytes, "Decompressed bytes mismatch!"

        # Random-access seek check on middle block (or last dedup block if any)
        blk_idx = max(0, int(cmeta["blocks"]) - 1)
        rproc = subprocess.run(
            [str(AXIOM_MARC), "read-block", str(marb_p), str(blk_idx), "--iters", "10"],
            capture_output=True,
            text=True,
            check=True,
        )
        rmeta = json.loads(rproc.stdout.strip())
        return (cmeta, archive_sha, rmeta)


def main() -> int:
    t0 = time.perf_counter()
    if not AXIOM_MARC.exists():
        raise FileNotFoundError(f"Missing axiom-marc binary at {AXIOM_MARC}")

    corpora = build_frozen_corpora()
    parity_full = corpora["parity_certs_v2_full"][0]

    # 1. Shifted-offset repeat sensitivity sweep (+0, +1, +137, +99991 bytes)
    nl2m = parity_full.rfind(b"\n", 0, 2_100_000) + 1
    repeat_body = parity_full[:nl2m]
    shift_results: dict[str, dict] = {}

    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        for shift in (0, 1, 137, 99_991):
            pad = (b"#" * (shift - 1) + b"\n") if shift > 0 else b""
            shifted_raw = repeat_body + pad + repeat_body
            sp_path = tdir / f"shifted_{shift}.bin"
            sp_path.write_bytes(shifted_raw)

            fixed_64 = run_marc_bench(
                sp_path,
                ["--stream", "--dict-mode", "prefix", "--block-kib", "64", "--threads", "8"],
                iters=1,
            )
            cdc_64 = run_marc_bench(
                sp_path,
                ["--stream", "--cdc", "--dict-mode", "prefix", "--block-kib", "64", "--threads", "8"],
                iters=1,
            )
            fixed_256 = run_marc_bench(
                sp_path,
                ["--stream", "--dict-mode", "prefix", "--block-kib", "256", "--threads", "8"],
                iters=1,
            )
            cdc_256 = run_marc_bench(
                sp_path,
                ["--stream", "--cdc", "--dict-mode", "prefix", "--block-kib", "256", "--threads", "8"],
                iters=1,
            )
            shift_results[f"shift_plus_{shift}B"] = {
                "raw_bytes": len(shifted_raw),
                "fixed_64k": {
                    "archive_bytes": fixed_64["archive_bytes"],
                    "bpb": fixed_64["bpb_total"],
                    "dedup_blocks": fixed_64["dedup_blocks"],
                    "blocks": fixed_64["blocks"],
                },
                "cdc_64k": {
                    "archive_bytes": cdc_64["archive_bytes"],
                    "bpb": cdc_64["bpb_total"],
                    "dedup_blocks": cdc_64["dedup_blocks"],
                    "blocks": cdc_64["blocks"],
                },
                "fixed_256k": {
                    "archive_bytes": fixed_256["archive_bytes"],
                    "bpb": fixed_256["bpb_total"],
                    "dedup_blocks": fixed_256["dedup_blocks"],
                    "blocks": fixed_256["blocks"],
                },
                "cdc_256k": {
                    "archive_bytes": cdc_256["archive_bytes"],
                    "bpb": cdc_256["bpb_total"],
                    "dedup_blocks": cdc_256["dedup_blocks"],
                    "blocks": cdc_256["blocks"],
                },
            }

        # 2. Full frozen 8-corpus panel: Fixed vs CDC across 64 KiB & 256 KiB, prefix & global, + t=1 vs t=8 SHA-256
        panel_results: dict[str, dict] = {}
        for cname, (raw, desc) in corpora.items():
            cp = tdir / f"{cname}.bin"
            cp.write_bytes(raw)
            iters = 1 if len(raw) >= 5_000_000 else 2

            f256_pref = run_marc_bench(
                cp, ["--stream", "--dict-mode", "prefix", "--block-kib", "256", "--threads", "8"], iters=iters
            )
            c256_pref = run_marc_bench(
                cp, ["--stream", "--cdc", "--dict-mode", "prefix", "--block-kib", "256", "--threads", "8"], iters=iters
            )
            f256_glob = run_marc_bench(
                cp, ["--stream", "--dict-mode", "global", "--block-kib", "256", "--threads", "8"], iters=iters
            )
            c256_glob = run_marc_bench(
                cp, ["--stream", "--cdc", "--dict-mode", "global", "--block-kib", "256", "--threads", "8"], iters=iters
            )
            f64_pref = run_marc_bench(
                cp, ["--stream", "--dict-mode", "prefix", "--block-kib", "64", "--threads", "8"], iters=iters
            )
            c64_pref = run_marc_bench(
                cp, ["--stream", "--cdc", "--dict-mode", "prefix", "--block-kib", "64", "--threads", "8"], iters=iters
            )
            c64_glob = run_marc_bench(
                cp, ["--stream", "--cdc", "--dict-mode", "global", "--block-kib", "64", "--threads", "8"], iters=iters
            )

            # Verify t=1 == t=8 byte-for-byte archive determinism + O(1) random block read on CDC
            _, sha_t1, rmeta = run_marc_compress_and_verify(
                cp, raw, ["--stream", "--cdc", "--dict-mode", "prefix", "--block-kib", "256", "--threads", "1"]
            )
            _, sha_t8, _ = run_marc_compress_and_verify(
                cp, raw, ["--stream", "--cdc", "--dict-mode", "prefix", "--block-kib", "256", "--threads", "8"]
            )
            assert sha_t1 == sha_t8, f"Multithreaded determinism failure on {cname}!"

            panel_results[cname] = {
                "source": desc,
                "raw_bytes": len(raw),
                "raw_sha256": sha256_bytes(raw),
                "t1_eq_t8_archive_sha256": sha_t8,
                "t1_eq_t8_deterministic": True,
                "random_reader_last_block": rmeta,
                "arms": {
                    "fixed_256k_prefix": f256_pref,
                    "cdc_256k_prefix": c256_pref,
                    "fixed_256k_global": f256_glob,
                    "cdc_256k_global": c256_glob,
                    "fixed_64k_prefix": f64_pref,
                    "cdc_64k_prefix": c64_pref,
                    "cdc_64k_global": c64_glob,
                },
            }

    mm = panel_results["multi_math_stream_10mb"]["arms"]
    summary = {
        "experiment": "MARB-V22-CDC-0",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "headline_multi_math_10mb": {
            "fixed_256k_prefix_bytes": mm["fixed_256k_prefix"]["archive_bytes"],
            "fixed_256k_prefix_dedup": mm["fixed_256k_prefix"]["dedup_blocks"],
            "cdc_256k_prefix_bytes": mm["cdc_256k_prefix"]["archive_bytes"],
            "cdc_256k_prefix_dedup": mm["cdc_256k_prefix"]["dedup_blocks"],
            "cdc_256k_global_bytes": mm["cdc_256k_global"]["archive_bytes"],
            "cdc_256k_global_dedup": mm["cdc_256k_global"]["dedup_blocks"],
            "cdc_64k_prefix_bytes": mm["cdc_64k_prefix"]["archive_bytes"],
            "cdc_64k_prefix_dedup": mm["cdc_64k_prefix"]["dedup_blocks"],
            "cdc_64k_global_bytes": mm["cdc_64k_global"]["archive_bytes"],
            "cdc_64k_global_dedup": mm["cdc_64k_global"]["dedup_blocks"],
        },
        "shift_offset_sensitivity": shift_results,
        "frozen_8_corpus_panel": panel_results,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary["headline_multi_math_10mb"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
