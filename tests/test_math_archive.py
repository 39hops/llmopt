"""Unit and round-trip tests for llmopt.archive (MARC v1)."""
from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from llmopt.archive import (
    MODE_MATH_ATOM_LAPLACE,
    MODE_MATH_ATOM_PPMC,
    MODE_STATIC_BYTE_O0,
    MODE_STRUCT_REWRITE_PPMC,
    BijectiveMathTokenizer,
    compress_marc,
    decompress_marc,
    sha256_hex,
)

REPO = Path(__file__).resolve().parent.parent


def test_bijective_math_tokenizer_arbitrary_bytes():
    raw = (
        b'{"cur": "Integral(21*x**2 + 9, x)", "nxt": "7*x**3 + 9*x"}\r\n'
        b'\x00\x01\x02\xff\xfeexample (x : \xe2\x84\x9d) : x = x := by ring\n'
    )
    tok = BijectiveMathTokenizer.mine(raw * 8)
    ser = tok.serialize_dict()
    tok2, end = BijectiveMathTokenizer.deserialize_dict(ser, 0)
    assert end == len(ser)
    ids = tok.encode(raw)
    assert tok2.decode(ids) == raw


@pytest.mark.parametrize(
    "mode",
    [
        MODE_STATIC_BYTE_O0,
        MODE_MATH_ATOM_LAPLACE,
        MODE_MATH_ATOM_PPMC,
        MODE_STRUCT_REWRITE_PPMC,
    ],
)
def test_marc_modes_roundtrip_crlf_and_unicode(mode: int):
    sample = (REPO / "data" / "axiom_phaseD_167.jsonl").read_bytes()[:8192]
    arc, meta = compress_marc(sample, mode=mode, order=2, allow_passthrough=False)
    dec = decompress_marc(arc)
    assert sha256_hex(dec) == sha256_hex(sample)
    assert dec == sample
    assert meta["total_archive_bytes"] == len(arc)


def test_marc_struct_ppmc_beats_flat_ppmc_on_rewrite_corpus():
    raw = (REPO / "data" / "axiom_phaseD_167.jsonl").read_bytes()
    arc_flat, _ = compress_marc(raw, mode=MODE_MATH_ATOM_PPMC, order=3)
    arc_struct, meta_s = compress_marc(raw, mode=MODE_STRUCT_REWRITE_PPMC, order=3)
    assert decompress_marc(arc_flat) == raw
    assert decompress_marc(arc_struct) == raw
    assert len(arc_struct) < len(arc_flat)
    assert meta_s["schema_bytes"] > 0


def test_marc_random_negative_control_passthrough_and_unguarded():
    # Deterministic pseudorandom stream (incompressible).
    blocks = [hashlib.sha256(f"neg-{i}".encode()).digest() for i in range(256)]
    rnd = b"".join(blocks)  # 8,192 bytes
    arc_guarded, meta_g = compress_marc(
        rnd, mode=MODE_STRUCT_REWRITE_PPMC, order=3, allow_passthrough=True
    )
    assert decompress_marc(arc_guarded) == rnd
    assert len(arc_guarded) == len(rnd) + 9
    assert meta_g["unguarded_archive_bytes"] > len(rnd)

    arc_unguarded, _ = compress_marc(
        rnd, mode=MODE_MATH_ATOM_PPMC, order=2, allow_passthrough=False
    )
    assert decompress_marc(arc_unguarded) == rnd
