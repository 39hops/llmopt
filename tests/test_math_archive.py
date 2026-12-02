"""Unit, boundary, and adversarial robustness tests for llmopt.archive (MARC v1)."""
from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path

import pytest

from llmopt.archive import (
    MAGIC,
    MODE_MATH_ATOM_LAPLACE,
    MODE_MATH_ATOM_PPMC,
    MODE_RAW_PASSTHROUGH,
    MODE_STATIC_BYTE_O0,
    MODE_STRUCT_REWRITE_PPMC,
    MODE_SYNTAX_REWRITE_PPMC,
    QUARTER,
    BijectiveMathTokenizer,
    _unpack_structured_jsonl,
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


@pytest.mark.parametrize(
    "mode",
    [
        MODE_STATIC_BYTE_O0,
        MODE_MATH_ATOM_LAPLACE,
        MODE_MATH_ATOM_PPMC,
        MODE_STRUCT_REWRITE_PPMC,
    ],
)
@pytest.mark.parametrize("allow_passthrough", [True, False])
def test_marc_empty_and_single_byte_inputs(mode: int, allow_passthrough: bool):
    for raw in [b"", b"\x00", b"x"]:
        arc, meta = compress_marc(
            raw, mode=mode, order=3, allow_passthrough=allow_passthrough
        )
        assert decompress_marc(arc) == raw
        assert meta["raw_bytes"] == len(raw)
        if allow_passthrough and raw == b"":
            assert len(arc) == 9


@pytest.mark.parametrize(
    "mode",
    [
        MODE_STATIC_BYTE_O0,
        MODE_MATH_ATOM_LAPLACE,
        MODE_MATH_ATOM_PPMC,
        MODE_STRUCT_REWRITE_PPMC,
    ],
)
def test_marc_all_256_byte_values_and_repetitive_runs(mode: int):
    all_bytes = bytes(range(256)) * 4
    arc1, _ = compress_marc(all_bytes, mode=mode, order=2, allow_passthrough=False)
    assert decompress_marc(arc1) == all_bytes

    # High-frequency run exercising count accumulation and rescaling.
    rep = b"A" * 50_000
    arc2, _ = compress_marc(rep, mode=mode, order=3, allow_passthrough=True)
    assert decompress_marc(arc2) == rep
    assert len(arc2) < 1200


def test_marc_structured_unicode_escapes_control_bytes_and_no_trailing_newline():
    # Exercises JSON escaped quotes, nested objects/lists, UTF-8 math symbols,
    # literal \x00/\x01/\x02 inside values, >=24B subtree copy, full-cell copy,
    # and missing final newline (last_sep_override).
    rows = [
        '{"id": 0, "cur": "Integral(cos(x**2 + 3*x + 1)**2, x) \\"∀x∈ℝ\\"", "nxt": "Subtree(cos(x**2 + 3*x + 1)**2) + C", "meta": [1, {"ok": true}]}\r\n',
        '{"id": 1, "cur": "Subtree(cos(x**2 + 3*x + 1)**2) + C", "nxt": "Next(cos(x**2 + 3*x + 1)**2) + \x00\x01\x02", "meta": [1, {"ok": true}]}\r\n',
        '{"id": 2, "cur": "Next(cos(x**2 + 3*x + 1)**2) + \x00\x01\x02", "nxt": "Final(cos(x**2 + 3*x + 1)**2)", "meta": [2, {"ok": false}]}\r\n',
        '{"id": 3, "cur": "Final(cos(x**2 + 3*x + 1)**2)", "nxt": "Done(0)", "meta": [2, {"ok": false}]}',
    ]
    raw = "".join(rows).encode("utf-8")
    arc, meta = compress_marc(
        raw, mode=MODE_STRUCT_REWRITE_PPMC, order=3, allow_passthrough=False
    )
    assert meta["mode"] == "marc_struct_ppmc_o3"
    assert meta["schema_bytes"] > 0
    assert decompress_marc(arc) == raw


def test_marc_rejects_malformed_truncated_and_amplification_archives():
    # 1. Truncated header / bad magic / unknown mode / max_output_bytes guard
    with pytest.raises(ValueError, match="truncated"):
        decompress_marc(b"MARC\x00")
    with pytest.raises(ValueError, match="bad MARC magic"):
        decompress_marc(b"NOPE\x00\x00\x00\x00\x00")
    with pytest.raises(ValueError, match="unknown MARC mode"):
        decompress_marc(struct.pack("<4sBI", MAGIC, 99, 0))
    with pytest.raises(ValueError, match="exceeds max_output_bytes"):
        decompress_marc(struct.pack("<4sBI", MAGIC, 0, 1024), max_output_bytes=512)

    # 2. Passthrough length mismatch (truncated and trailing garbage)
    with pytest.raises(ValueError, match="passthrough"):
        decompress_marc(struct.pack("<4sBI", MAGIC, MODE_RAW_PASSTHROUGH, 5) + b"abc")
    with pytest.raises(ValueError, match="passthrough"):
        decompress_marc(struct.pack("<4sBI", MAGIC, MODE_RAW_PASSTHROUGH, 3) + b"abcd")

    # 3. Static byte O0 malformed counts (zero count, overflow count, truncated table)
    with pytest.raises(ValueError, match="truncated"):
        decompress_marc(struct.pack("<4sBI", MAGIC, MODE_STATIC_BYTE_O0, 4) + b"\x00" * 20)
    zero_counts = [1] * 256
    zero_counts[7] = 0
    with pytest.raises(ValueError, match="invalid static byte count"):
        decompress_marc(
            struct.pack("<4sBI", MAGIC, MODE_STATIC_BYTE_O0, 1)
            + struct.pack("<256I", *zero_counts)
            + b"\x80"
        )
    huge_counts = [QUARTER // 128] * 256
    with pytest.raises(ValueError, match="static total frequency"):
        decompress_marc(
            struct.pack("<4sBI", MAGIC, MODE_STATIC_BYTE_O0, 1)
            + struct.pack("<256I", *huge_counts)
            + b"\x80"
        )

    # 4. Modes 2 & 3: invalid order, token-count amplification bomb, duplicate/oversize dict
    with pytest.raises(ValueError, match="context order"):
        decompress_marc(
            struct.pack("<4sBIBI", MAGIC, MODE_MATH_ATOM_PPMC, 10, 99, 10)
            + struct.pack("<H", 0)
            + b"\x80"
        )
    with pytest.raises(ValueError, match="invalid token count"):
        # Claims 1,000,000 tokens for raw_len=8!
        decompress_marc(
            struct.pack("<4sBIBI", MAGIC, MODE_MATH_ATOM_PPMC, 8, 3, 1_000_000)
            + struct.pack("<H", 0)
            + b"\x80"
        )
    with pytest.raises(ValueError, match="duplicate atom"):
        dup_dict = struct.pack("<H", 2) + b"\x02ab\x02ab"
        decompress_marc(
            struct.pack("<4sBIBI", MAGIC, MODE_MATH_ATOM_LAPLACE, 4, 1, 2)
            + dup_dict
            + b"\x80"
        )
    with pytest.raises(ValueError, match="outside \\[2, 64\\]"):
        bad_len_dict = struct.pack("<H", 1) + b"\x01a"
        BijectiveMathTokenizer.deserialize_dict(bad_len_dict, 0)

    # 5. Structured Mode 4 corrupted escapes, bad ref indices, out-of-bounds span copies
    valid_schema = (
        struct.pack("<IB", 4, 2)
        + b"\x07\x00{\"a\": \""
        + b"\x09\x00\", \"b\": \""
        + b"\x03\x00\"}\n"
        + b"\x00"  # has_override = 0
        + struct.pack("<I", 2)  # cp_len = 2
        + bytes([5, 10])  # off=5, ln=10
    )
    # Out-of-bounds full-cell ref 0x8F on col 0 row 0 (refs is empty!)
    bad_full_ref = b"\x00\x8f\x01" + b"x\x01" * 3 + b"\x02" + b"y\x01" * 4 + b"\x02"
    with pytest.raises(ValueError, match="full-cell ref index"):
        _unpack_structured_jsonl(valid_schema, 0, bad_full_ref, 200)

    # Out-of-bounds span copy (off=5, ln=10 on a 4-byte ref "abcd"!)
    bad_span = (
        b"abcd\x01" * 4 + b"\x02" + b"\x00\x10\x01" + b"y\x01" * 3 + b"\x02"
    )
    with pytest.raises(ValueError, match="out-of-bounds span copy"):
        _unpack_structured_jsonl(valid_schema, 0, bad_span, 200)

    # Unknown escape tag 0x00 0x7f
    schema_no_cp = valid_schema[:-6] + struct.pack("<I", 0)
    bad_tag = b"\x00\x7f\x01" + b"x\x01" * 3 + b"\x02" + b"y\x01" * 4 + b"\x02"
    with pytest.raises(ValueError, match="unknown escape tag"):
        _unpack_structured_jsonl(schema_no_cp, 0, bad_tag, 200)

    # Declared raw_len mismatch on valid header + wrong raw_len
    arc_valid, _ = compress_marc(b"hello math world! " * 20, mode=MODE_MATH_ATOM_PPMC)
    tampered = bytearray(arc_valid)
    struct.pack_into("<I", tampered, 5, len(b"hello math world! " * 20) + 5)
    with pytest.raises(ValueError, match="decoded length|exceeds max_output_bytes"):
        decompress_marc(bytes(tampered))


def test_marc_mode5_lean_syntax_projection_and_arbitrary_residual():
    raw = (REPO / "data" / "lean_certs_500.jsonl").read_bytes()
    arc4, _ = compress_marc(raw, mode=MODE_STRUCT_REWRITE_PPMC, order=3)
    arc5, meta5 = compress_marc(raw, mode=MODE_SYNTAX_REWRITE_PPMC, order=3)
    assert decompress_marc(arc5) == raw
    assert sha256_hex(decompress_marc(arc5)) == sha256_hex(raw)
    assert len(arc5) < 4200
    assert len(arc5) < len(arc4)
    assert meta5["syntax_stats"]["lean_exact_raw_hits"] > 100

    # Adversarial non-matching / custom Lean rows must still reconstruct bit-for-bit.
    custom = (
        b'{"id":"x0","lhs":"(cos(x) + 1)**2","rhs":"cos(x)**2 + 2*cos(x) + 1","lean":"CUSTOM HEADER  example (a1 x : \xe2\x84\x9d) :  WEIRD SPACING  \x00\x01\x02","tactic":"ring","atoms":{"a1":"cos(x)"}}\n'
        b'{"id":"x1","lhs":"x/y","rhs":"x*y^-1","lean":"example (x y : \xe2\x84\x9d) (h1 : y \xe2\x89\xa0 0) : x/y = x*(1/y) := by field_simp; ring","tactic":"field_simp; ring","atoms":{}}\n'
        b'{"id":"x2","lhs":"(cos(x) + 1)**2","rhs":"cos(x)**2 + 2*cos(x) + 1","lean":"example (a1 x : \xe2\x84\x9d) : (a1 + 1)^2 = 2*a1 + a1^2 + 1 := by ring","tactic":"ring","atoms":{"a1":"cos(x)"}}\n'
        b'{"id":"x3","lhs":"123","rhs":456,"lean":["not","a","string"],"tactic":"rfl","atoms":"bad"}\n'
    )
    arc_c, _ = compress_marc(custom, mode=MODE_SYNTAX_REWRITE_PPMC, order=3, allow_passthrough=False)
    assert decompress_marc(arc_c) == custom


def test_marc_v1_golden_fixtures_parity():
    fix_dir = REPO / "tests" / "fixtures" / "marc_v1"
    manifest = json.loads((fix_dir / "manifest.json").read_text())
    for item in manifest:
        raw = (fix_dir / f"{item['name']}.raw").read_bytes()
        expected_marc = (fix_dir / f"{item['name']}.marc").read_bytes()
        assert sha256_hex(raw) == item["raw_sha256"]
        assert sha256_hex(expected_marc) == item["archive_sha256"]
        assert decompress_marc(expected_marc) == raw
        re_encoded, _ = compress_marc(
            raw,
            mode=item["mode"],
            order=item["order"],
            allow_passthrough=item["allow_passthrough"],
        )
        assert re_encoded == expected_marc
