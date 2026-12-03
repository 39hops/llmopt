"""Regression tests for hyperoctahedral weight-space circuit invariants and
MARC Mode 5 long-distance subtree / new Lean tactic compatibility.
"""
from __future__ import annotations

import struct

import pytest
import torch

from llmopt.archive import (
    MAGIC,
    MODE_SYNTAX_REWRITE_PPMC,
    BijectiveMathTokenizer,
    _encode_ppmc_tokens,
    _predict_lean_json_cells,
    decompress_marc,
)
from llmopt.weightspace.circuits import (
    apply_hyperoctahedral_gauge,
    apply_row_only_perm,
    extract_gauge_circuit22,
    extract_gauge_circuit23_jet4,
    extract_gauge_circuit26,
    extract_gauge_poly_paths17,
    extract_origin_jet_higher,
)
from llmopt.weightspace.reader import _LAYER_IDS, HIDDEN, WeightReader, tokenize
from llmopt.weightspace.subjects import canonicalize, forward


def _sample_weights(seed: int = 42) -> list[torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    return [
        torch.randn((HIDDEN, 1), generator=g),
        torch.randn((HIDDEN,), generator=g),
        torch.randn((HIDDEN, HIDDEN), generator=g),
        torch.randn((HIDDEN,), generator=g),
        torch.randn((1, HIDDEN), generator=g),
        torch.randn((1,), generator=g),
    ]


def test_hyperoctahedral_gauge_preserves_function_and_circuit_invariants():
    w = _sample_weights(7)
    g = torch.Generator().manual_seed(99)
    p1 = torch.randperm(HIDDEN, generator=g)
    p2 = torch.randperm(HIDDEN, generator=g)
    s1 = torch.where(torch.randint(0, 2, (HIDDEN,), generator=g) == 0, -1.0, 1.0)
    s2 = torch.where(torch.randint(0, 2, (HIDDEN,), generator=g) == 0, -1.0, 1.0)
    s1[0] = -1.0
    s2[0] = -1.0

    wg = apply_hyperoctahedral_gauge(w, p1, s1, p2, s2)
    x = torch.linspace(-2.0, 2.0, 64)[:, None]
    assert torch.allclose(forward(w, x), forward(wg, x), atol=1e-5)

    # Canonicalization by incoming row norm breaks under sign-flip gauge:
    c_orig = canonicalize(w)
    c_gauge = canonicalize(wg)
    assert not torch.allclose(c_orig[2], c_gauge[2], atol=1e-3)

    # Gauge-circuit probes remain invariant under full (Z_2^16 x| S_16)^2:
    assert torch.allclose(
        extract_gauge_poly_paths17(w), extract_gauge_poly_paths17(wg), atol=1e-5
    )
    assert torch.allclose(
        extract_gauge_circuit22(w), extract_gauge_circuit22(wg), atol=1e-5
    )


def test_row_only_permutation_exposes_wiring_blindness_vs_circuit_probe():
    torch.manual_seed(11)
    w = _sample_weights(11)
    p1 = torch.tensor([(i + 3) % HIDDEN for i in range(HIDDEN)])
    p2 = torch.tensor([(i + 5) % HIDDEN for i in range(HIDDEN)])
    wr = apply_row_only_perm(w, p1, p2)

    x = torch.linspace(-2.0, 2.0, 64)[:, None]
    assert float((forward(w, x) - forward(wr, x)).abs().max()) > 0.1

    # WeightReader logits are invariant to row-only wiring destruction:
    reader = WeightReader(n_families=4, d_model=32, n_layers=2, n_heads=4).eval()
    with torch.no_grad():
        t_orig = tokenize(w)[None, :]
        t_dest = tokenize(wr)[None, :]
        lids = _LAYER_IDS[None, :]
        diff_wr = float((reader(t_orig, lids) - reader(t_dest, lids)).abs().max())
    assert diff_wr < 1e-5

    # Cross-layer circuit invariants detect broken wiring immediately:
    diff_circ = float(
        (extract_gauge_circuit22(w) - extract_gauge_circuit22(wr)).abs().max()
    )
    assert diff_circ > 0.1


def test_mode5_predict_lean_supports_new_div_clear_tactic_and_tag06_decode():
    pred = _predict_lean_json_cells(
        b'"(x**2 - 1)/(x - 1)"',
        b'"x + 1"',
        b'"(repeat simp (disch := ...) only [div_eq_div_iff] at *); try ring_nf"',
        b'{}',
    )
    assert pred is not None
    assert b"(h1 : x - 1 " in pred[0]

    # Hand-craft a minimal 4-row Mode 5 archive using tag 0x06 long-distance subtree copy
    # from row 0 into row 3 of column 0.
    r0 = b'"Integral(cos(3*x**2 + 2*x + 1), x)"'
    r1 = b'"a"'
    r2 = b'"b"'
    r3 = r0  # copied via 0x00 0x06 from committed col_arena (back_dist = len(r0)+6, ln = len(r0))
    raw = (
        b'{"e":' + r0 + b"}\n"
        b'{"e":' + r1 + b"}\n"
        b'{"e":' + r2 + b"}\n"
        b'{"e":' + r3 + b"}\n"
    )
    committed = len(r0) + len(r1) + len(r2)
    cp = struct.pack("<HB", committed, len(r0))
    col_stream = r0 + b"\x01" + r1 + b"\x01" + r2 + b"\x01\x00\x06\x01\x02"
    seps = [b'{"e":', b"}\n"]
    schema = bytearray(struct.pack("<IB", 4, 1))
    for s in seps:
        schema.extend(struct.pack("<H", len(s)) + s)
    schema.append(0)
    schema.extend(struct.pack("<I", len(cp)) + cp)

    tok = BijectiveMathTokenizer([])
    tokens = tok.encode(col_stream)
    payload, _ = _encode_ppmc_tokens(tokens, tok.vocab_size, 2)
    dict_b = tok.serialize_dict()
    hdr = struct.pack("<4sBIBI", MAGIC, MODE_SYNTAX_REWRITE_PPMC, len(raw), 2, len(tokens))
    arc = hdr + bytes(schema) + dict_b + payload
    assert decompress_marc(arc) == raw

    # Out-of-bounds back_dist must raise ValueError
    bad_cp = struct.pack("<HB", committed + 5, len(r0))
    bad_schema = bytearray(struct.pack("<IB", 4, 1))
    for s in seps:
        bad_schema.extend(struct.pack("<H", len(s)) + s)
    bad_schema.append(0)
    bad_schema.extend(struct.pack("<I", len(bad_cp)) + bad_cp)
    bad_arc = hdr + bytes(bad_schema) + dict_b + payload
    with pytest.raises(ValueError, match="long subtree"):
        decompress_marc(bad_arc)


def test_fourth_and_fifth_order_origin_jet_contractions_match_autograd_and_gauge():
    w = _sample_weights(17)
    w64 = [t.double() for t in w]
    x0 = torch.zeros((1, 1), dtype=torch.float64, requires_grad=True)
    h1 = torch.tanh(x0 @ w64[0].T + w64[1])
    h2 = torch.tanh(h1 @ w64[2].T + w64[3])
    y = (h2 @ w64[4].T + w64[5])[0, 0]

    d1 = torch.autograd.grad(y, x0, create_graph=True)[0][0, 0]
    d2 = torch.autograd.grad(d1, x0, create_graph=True)[0][0, 0]
    d3 = torch.autograd.grad(d2, x0, create_graph=True)[0][0, 0]
    d4 = torch.autograd.grad(d3, x0, create_graph=True)[0][0, 0]
    d5 = torch.autograd.grad(d4, x0, create_graph=False)[0][0, 0]

    c4, c5, _, _ = extract_origin_jet_higher(w)
    assert abs(c4 - float(d4.detach()) / 24.0) < 1e-10
    assert abs(c5 - float(d5.detach()) / 120.0) < 1e-10

    g = torch.Generator().manual_seed(123)
    p1 = torch.randperm(HIDDEN, generator=g)
    p2 = torch.randperm(HIDDEN, generator=g)
    s1 = torch.where(torch.randint(0, 2, (HIDDEN,), generator=g) == 0, -1.0, 1.0)
    s2 = torch.where(torch.randint(0, 2, (HIDDEN,), generator=g) == 0, -1.0, 1.0)
    wg = apply_hyperoctahedral_gauge(w, p1, s1, p2, s2)
    assert torch.allclose(
        extract_gauge_circuit23_jet4(w), extract_gauge_circuit23_jet4(wg), atol=1e-5
    )
    assert torch.allclose(
        extract_gauge_circuit26(w), extract_gauge_circuit26(wg), atol=1e-5
    )
