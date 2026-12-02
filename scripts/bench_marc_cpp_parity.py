"""Cross-language byte-for-byte parity & Release throughput benchmark between
Python `llmopt/archive.py` and `axiom` C++23 `axiom-marc` (`ax::marc`).

Usage:
    python3 scripts/bench_marc_cpp_parity.py --axiom-marc /Users/artin/code/axiom/build-rel/axiom-marc
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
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


def _run_cpp_compress(
    bin_path: Path,
    raw: bytes,
    mode: int,
    order: int,
    allow_passthrough: bool,
    tmp_dir: Path,
) -> tuple[bytes, dict]:
    in_f = tmp_dir / "in.bin"
    out_f = tmp_dir / "out.marc"
    in_f.write_bytes(raw)
    cmd = [
        str(bin_path),
        "compress",
        str(in_f),
        str(out_f),
        "--mode",
        str(mode),
        "--order",
        str(order),
    ]
    if not allow_passthrough:
        cmd.append("--no-passthrough")
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    meta = json.loads(proc.stdout.strip())
    return out_f.read_bytes(), meta


def _run_cpp_decompress(bin_path: Path, arc: bytes, tmp_dir: Path) -> bytes:
    in_f = tmp_dir / "arc.marc"
    out_f = tmp_dir / "dec.bin"
    in_f.write_bytes(arc)
    subprocess.run(
        [str(bin_path), "decompress", str(in_f), str(out_f)],
        capture_output=True,
        text=True,
        check=True,
    )
    return out_f.read_bytes()


def _run_cpp_bench(
    bin_path: Path, raw: bytes, mode: int, order: int, iters: int, tmp_dir: Path
) -> dict:
    in_f = tmp_dir / "bench_in.bin"
    in_f.write_bytes(raw)
    proc = subprocess.run(
        [
            str(bin_path),
            "bench",
            str(in_f),
            "--mode",
            str(mode),
            "--order",
            str(order),
            "--iters",
            str(iters),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout.strip())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--axiom-marc",
        type=Path,
        default=Path("/Users/artin/code/axiom/build-rel/axiom-marc"),
    )
    ap.add_argument(
        "--write-fixtures-dir",
        type=Path,
        default=REPO / "tests" / "fixtures" / "marc_v1",
    )
    args = ap.parse_args()

    bin_path: Path = args.axiom_marc.resolve()
    if not bin_path.exists():
        raise FileNotFoundError(f"axiom-marc binary not found: {bin_path}")

    out_dir = REPO / "logs" / "audit_2026_12_02_marc"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "marc_cpp_parity_and_throughput.json"

    # 1. Edge cases + mode matrix byte-for-byte parity
    rnd_4k = b"".join(
        hashlib.sha256(f"parity-rnd-{i}".encode()).digest() for i in range(128)
    )
    structured_fixture = (
        b'{"step": 0, "cur": "Integral(21*x**2 + cos(x)**2, x)", "nxt": "7*x**3 + Integral(cos(x)**2, x)"}\r\n'
        b'{"step": 1, "cur": "7*x**3 + Integral(cos(x)**2, x)", "nxt": "7*x**3 + x/2 + sin(2*x)/4"}\r\n'
        b'{"step": 2, "cur": "7*x**3 + x/2 + sin(2*x)/4", "nxt": "Done(7*x**3 + x/2 + sin(2*x)/4)"}\r\n'
        b'{"step": 3, "cur": "Done(7*x**3 + x/2 + sin(2*x)/4)", "nxt": "Verified(\\u2200x\\in\\u211d)"}'
    )
    edge_cases = [
        ("empty", b""),
        ("single_nul", b"\x00"),
        ("all_256_bytes", bytes(range(256)) * 2),
        ("run_10k_A", b"A" * 10_000),
        ("random_4k", rnd_4k),
        ("structured_chain_4rows", structured_fixture),
    ]

    parity_checks = []
    with tempfile.TemporaryDirectory() as td:
        tmp_dir = Path(td)
        for name, raw in edge_cases:
            for mode in [
                MODE_STATIC_BYTE_O0,
                MODE_MATH_ATOM_LAPLACE,
                MODE_MATH_ATOM_PPMC,
                MODE_STRUCT_REWRITE_PPMC,
            ]:
                for pt in [True, False]:
                    order = 0 if mode == MODE_STATIC_BYTE_O0 else (2 if mode == MODE_MATH_ATOM_LAPLACE else 3)
                    py_arc, py_meta = compress_marc(
                        raw, mode=mode, order=order, allow_passthrough=pt
                    )
                    cpp_arc, cpp_meta = _run_cpp_compress(
                        bin_path, raw, mode, order, pt, tmp_dir
                    )
                    py_to_cpp_dec = _run_cpp_decompress(bin_path, py_arc, tmp_dir)
                    cpp_to_py_dec = decompress_marc(cpp_arc)

                    encoded_equal = py_arc == cpp_arc
                    py_to_cpp_ok = py_to_cpp_dec == raw
                    cpp_to_py_ok = cpp_to_py_dec == raw
                    if not (encoded_equal and py_to_cpp_ok and cpp_to_py_ok):
                        raise RuntimeError(
                            f"PARITY FAILURE on {name} mode={mode} pt={pt}: "
                            f"encoded_equal={encoded_equal} (py={len(py_arc)} vs cpp={len(cpp_arc)}), "
                            f"py->cpp={py_to_cpp_ok}, cpp->py={cpp_to_py_ok}"
                        )
                    parity_checks.append(
                        {
                            "case": name,
                            "mode": mode,
                            "order": order,
                            "allow_passthrough": pt,
                            "raw_bytes": len(raw),
                            "archive_bytes": len(py_arc),
                            "archive_sha256": sha256_hex(py_arc),
                            "encoded_byte_identical": encoded_equal,
                            "py_to_cpp_verified": py_to_cpp_ok,
                            "cpp_to_py_verified": cpp_to_py_ok,
                        }
                    )

        print(
            f"[PASS] {len(parity_checks)}/{len(parity_checks)} synthetic mode-matrix cases byte-for-byte identical!",
            flush=True,
        )

        # Write compact frozen golden fixtures for CI in both repos
        fix_dir: Path = args.write_fixtures_dir
        fix_dir.mkdir(parents=True, exist_ok=True)
        fixture_specs = [
            ("mode0_passthrough_rnd256", rnd_4k[:256], MODE_STRUCT_REWRITE_PPMC, 3, True),
            ("mode1_static_o0", structured_fixture, MODE_STATIC_BYTE_O0, 0, False),
            ("mode2_atom_laplace_o2", structured_fixture, MODE_MATH_ATOM_LAPLACE, 2, False),
            ("mode3_atom_ppmc_o3", structured_fixture, MODE_MATH_ATOM_PPMC, 3, False),
            ("mode4_struct_ppmc_o3", structured_fixture, MODE_STRUCT_REWRITE_PPMC, 3, False),
        ]
        fixture_manifest = []
        for fname, fraw, fmode, forder, fpt in fixture_specs:
            farc, _ = compress_marc(fraw, mode=fmode, order=forder, allow_passthrough=fpt)
            (fix_dir / f"{fname}.raw").write_bytes(fraw)
            (fix_dir / f"{fname}.marc").write_bytes(farc)
            fixture_manifest.append(
                {
                    "name": fname,
                    "mode": fmode,
                    "order": forder,
                    "allow_passthrough": fpt,
                    "raw_bytes": len(fraw),
                    "raw_sha256": sha256_hex(fraw),
                    "archive_bytes": len(farc),
                    "archive_sha256": sha256_hex(farc),
                }
            )
        (fix_dir / "manifest.json").write_text(json.dumps(fixture_manifest, indent=2) + "\n")

        # 2. Real corpus parity + Release throughput across file sizes (small -> 5.3 MB)
        real_corpora = [
            ("e3_battery50_txt", (REPO / "data" / "e3_battery50.txt").read_bytes(), 20),
            ("ode_chains", (REPO / "data" / "ode_chains.jsonl").read_bytes(), 15),
            ("axiom_phaseD_167", (REPO / "data" / "axiom_phaseD_167.jsonl").read_bytes(), 15),
            ("lean_certs_500", (REPO / "data" / "lean_certs_500.jsonl").read_bytes(), 10),
            ("engine_regret_labels", (REPO / "data" / "engine_regret_labels.jsonl").read_bytes(), 10),
            ("champion_harvest", (REPO / "data" / "champion_harvest.jsonl").read_bytes(), 10),
            ("micromodel_calc_l4_shard0", (REPO / "data" / "micromodel_calc_l4_shard0.jsonl").read_bytes(), 8),
            (
                "zx_farm1_held_500",
                b"".join((REPO / "data" / "zx_farm1_held.jsonl").read_bytes().splitlines(keepends=True)[:500]),
                8,
            ),
            ("incomp_atlas_npz", (REPO / "data" / "anim" / "atlas.npz").read_bytes(), 5),
            ("zx_farm1_full_2mb", (REPO / "data" / "zx_farm1_held.jsonl").read_bytes(), 3),
            (
                "parity_certs_v2_full_5mb",
                (REPO / "scratch" / "lean_real_corpus" / "parity_certs_v2.jsonl").read_bytes(),
                3,
            ),
        ]

        corpus_benchmarks = []
        for cname, raw, cpp_iters in real_corpora:
            cpp_res = _run_cpp_bench(bin_path, raw, MODE_STRUCT_REWRITE_PPMC, 3, cpp_iters, tmp_dir)

            # Time Python on <= 400 KB; on multi-MB corpora run 1 pass for exact byte parity & timing
            t0 = time.perf_counter()
            py_arc, py_meta = compress_marc(raw, mode=MODE_STRUCT_REWRITE_PPMC, order=3, allow_passthrough=True)
            py_enc_s = time.perf_counter() - t0

            t1 = time.perf_counter()
            py_dec = decompress_marc(py_arc)
            py_dec_s = time.perf_counter() - t1

            if py_dec != raw:
                raise RuntimeError(f"Python round-trip mismatch on {cname}")
            py_arc_sha = sha256_hex(py_arc)
            if py_arc_sha != cpp_res["archive_sha256"]:
                raise RuntimeError(
                    f"Encoded SHA mismatch on {cname}: py={py_arc_sha} vs cpp={cpp_res['archive_sha256']}"
                )
            # Also verify cross-decode on real corpus
            cpp_dec_from_py = _run_cpp_decompress(bin_path, py_arc, tmp_dir)
            if cpp_dec_from_py != raw:
                raise RuntimeError(f"py->cpp decode mismatch on {cname}")

            mib = len(raw) / (1024.0 * 1024.0)
            py_enc_mb_s = mib / py_enc_s if py_enc_s > 0 else 0.0
            py_dec_mb_s = mib / py_dec_s if py_dec_s > 0 else 0.0
            enc_speedup = cpp_res["encode_mb_s"] / py_enc_mb_s if py_enc_mb_s > 0 else 0.0
            dec_speedup = cpp_res["decode_mb_s"] / py_dec_mb_s if py_dec_mb_s > 0 else 0.0

            entry = {
                "corpus": cname,
                "raw_bytes": len(raw),
                "raw_sha256": sha256_hex(raw),
                "archive_bytes": len(py_arc),
                "archive_sha256": py_arc_sha,
                "effective_mode": py_meta["mode"],
                "bpb_total": py_meta["bpb_total"],
                "ratio_vs_raw": py_meta["ratio_vs_raw"],
                "encoded_byte_identical": True,
                "py_to_cpp_verified": True,
                "cpp_to_py_verified": True,
                "py_encode_s": round(py_enc_s, 5),
                "py_decode_s": round(py_dec_s, 5),
                "py_encode_mb_s": round(py_enc_mb_s, 3),
                "py_decode_mb_s": round(py_dec_mb_s, 3),
                "cpp_iters": cpp_iters,
                "cpp_encode_s": round(cpp_res["encode_s"], 6),
                "cpp_decode_s": round(cpp_res["decode_s"], 6),
                "cpp_encode_mb_s": round(cpp_res["encode_mb_s"], 3),
                "cpp_decode_mb_s": round(cpp_res["decode_mb_s"], 3),
                "cpp_peak_rss_mib": round(cpp_res["peak_rss_mib"], 2),
                "encode_speedup_x": round(enc_speedup, 2),
                "decode_speedup_x": round(dec_speedup, 2),
            }
            corpus_benchmarks.append(entry)
            print(
                f"  {cname:26s} | raw={len(raw):9,d} B -> {len(py_arc):7,d} B ({py_meta['ratio_vs_raw']:6.2f}x) | "
                f"Py {py_enc_mb_s:5.2f}/{py_dec_mb_s:5.2f} MB/s -> "
                f"C++ {cpp_res['encode_mb_s']:6.2f}/{cpp_res['decode_mb_s']:6.2f} MB/s "
                f"({enc_speedup:5.1f}x / {dec_speedup:5.1f}x) | RSS={cpp_res['peak_rss_mib']:5.1f} MiB | SHA==SHA",
                flush=True,
            )

    summary = {
        "experiment": "AXIOM-MARC-CPP23-PARITY-AND-BENCH",
        "synthetic_mode_matrix_count": len(parity_checks),
        "all_encoded_byte_identical": True,
        "golden_fixtures": fixture_manifest,
        "corpus_benchmarks": corpus_benchmarks,
    }
    out_json.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nWrote {out_json}", flush=True)


if __name__ == "__main__":
    main()
