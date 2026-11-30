"""Standalone deterministic integer arithmetic coding proof of concept.

Pure-integer 32-bit arithmetic coder (Witten-Neal-Cleary E1/E2/E3
renormalization; zero floating-point operations in the coder) with:
  1. Static order-0 and order-1 integer frequency-table archives
     (predictor table serialized explicitly in the archive header).
  2. Online / prequential order-0 and order-2 adaptive integer predictors
     (encoder and decoder start from the same deterministic initial state
     and apply identical integer updates after each symbol — zero model
     bytes transmitted).
  3. Exact byte-for-byte round-trip verification and full archive-size
     accounting (header + predictor + payload + termination) against
     theoretical Shannon/cross-entropy coding lengths.

Zero external dependencies beyond Python stdlib for the codec itself.
Separate from production model serving.
"""
from __future__ import annotations

import json
import math
import struct
import time
from pathlib import Path
from typing import Sequence

PRECISION = 32
FULL = 1 << PRECISION
HALF = FULL >> 1
QUARTER = HALF >> 1
THREE_QUARTER = HALF + QUARTER
MASK = FULL - 1


class BitWriter:
    def __init__(self) -> None:
        self._buf = bytearray()
        self._cur = 0
        self._nbits = 0

    def write_bit(self, bit: int) -> None:
        self._cur = (self._cur << 1) | (bit & 1)
        self._nbits += 1
        if self._nbits == 8:
            self._buf.append(self._cur)
            self._cur = 0
            self._nbits = 0

    def finish(self) -> bytes:
        if self._nbits > 0:
            self._buf.append(self._cur << (8 - self._nbits))
            self._cur = 0
            self._nbits = 0
        return bytes(self._buf)


class BitReader:
    def __init__(self, data: bytes) -> None:
        self._data = data
        self._idx = 0
        self._nbits = 0
        self._cur = 0

    def read_bit(self) -> int:
        if self._nbits == 0:
            if self._idx < len(self._data):
                self._cur = self._data[self._idx]
                self._idx += 1
            else:
                self._cur = 0
            self._nbits = 8
        self._nbits -= 1
        return (self._cur >> self._nbits) & 1


class IntArithEncoder:
    """Exact 32-bit integer arithmetic encoder (no floats)."""

    def __init__(self) -> None:
        self.low = 0
        self.high = MASK
        self.pending = 0
        self.bw = BitWriter()

    def _emit(self, bit: int) -> None:
        self.bw.write_bit(bit)
        inv = 1 - bit
        while self.pending > 0:
            self.bw.write_bit(inv)
            self.pending -= 1

    def encode_symbol(self, cum_lo: int, cum_hi: int, total: int) -> None:
        assert 0 <= cum_lo < cum_hi <= total < QUARTER
        rng = self.high - self.low + 1
        self.high = self.low + (rng * cum_hi) // total - 1
        self.low = self.low + (rng * cum_lo) // total
        while True:
            if self.high < HALF:
                self._emit(0)
            elif self.low >= HALF:
                self._emit(1)
                self.low -= HALF
                self.high -= HALF
            elif self.low >= QUARTER and self.high < THREE_QUARTER:
                self.pending += 1
                self.low -= QUARTER
                self.high -= QUARTER
            else:
                break
            self.low = (self.low << 1) & MASK
            self.high = ((self.high << 1) | 1) & MASK

    def finish(self) -> bytes:
        self.pending += 1
        self._emit(0 if self.low < QUARTER else 1)
        return self.bw.finish()


class IntArithDecoder:
    """Exact 32-bit integer arithmetic decoder (no floats)."""

    def __init__(self, data: bytes) -> None:
        self.low = 0
        self.high = MASK
        self.br = BitReader(data)
        self.value = 0
        for _ in range(PRECISION):
            self.value = (self.value << 1) | self.br.read_bit()

    def decode_symbol(self, cum_freqs: Sequence[int]) -> int:
        total = cum_freqs[-1]
        assert total < QUARTER
        rng = self.high - self.low + 1
        target = ((self.value - self.low + 1) * total - 1) // rng
        # Binary search for sym with cum_freqs[sym] <= target < cum_freqs[sym+1]
        lo, hi = 0, len(cum_freqs) - 2
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if cum_freqs[mid] <= target:
                lo = mid
            else:
                hi = mid - 1
        sym = lo
        cum_lo, cum_hi = cum_freqs[sym], cum_freqs[sym + 1]
        self.high = self.low + (rng * cum_hi) // total - 1
        self.low = self.low + (rng * cum_lo) // total
        while True:
            if self.high < HALF:
                pass
            elif self.low >= HALF:
                self.value -= HALF
                self.low -= HALF
                self.high -= HALF
            elif self.low >= QUARTER and self.high < THREE_QUARTER:
                self.value -= QUARTER
                self.low -= QUARTER
                self.high -= QUARTER
            else:
                break
            self.low = (self.low << 1) & MASK
            self.high = ((self.high << 1) | 1) & MASK
            self.value = ((self.value << 1) | self.br.read_bit()) & MASK
        return sym


def _cum_from_counts(counts: Sequence[int]) -> list[int]:
    cum = [0]
    acc = 0
    for c in counts:
        acc += c
        cum.append(acc)
    return cum


# --------------------------------------------------------- Static archive

def encode_static_o0(symbols: Sequence[int], vocab: int) -> tuple[bytes, dict]:
    """Static order-0 archive: magic(4B) + vocab(2B) + n(4B) + freqs(4B*V) + bits."""
    t0 = time.perf_counter()
    counts = [1] * vocab  # Laplace +1 ensures every symbol has nonzero mass
    for s in symbols:
        counts[s] += 1
    cum = _cum_from_counts(counts)
    total = cum[-1]

    enc = IntArithEncoder()
    ideal_bits = 0.0
    for s in symbols:
        enc.encode_symbol(cum[s], cum[s + 1], total)
        ideal_bits += -math.log2(counts[s] / total)
    payload = enc.finish()

    header = struct.pack("<4sHI", b"AC0S", vocab, len(symbols))
    model_bytes = struct.pack(f"<{vocab}I", *counts)
    archive = header + model_bytes + payload
    enc_s = time.perf_counter() - t0
    return archive, {
        "mode": "static_order0",
        "n_symbols": len(symbols),
        "vocab": vocab,
        "header_bytes": len(header),
        "predictor_bytes": len(model_bytes),
        "payload_bytes": len(payload),
        "total_archive_bytes": len(archive),
        "theoretical_bits": round(ideal_bits, 2),
        "actual_payload_bits": len(payload) * 8,
        "actual_total_bits": len(archive) * 8,
        "bpt_payload": round((len(payload) * 8) / max(len(symbols), 1), 4),
        "bpt_total": round((len(archive) * 8) / max(len(symbols), 1), 4),
        "encode_s": round(enc_s, 4),
    }


def decode_static_o0(archive: bytes) -> list[int]:
    magic, vocab, n = struct.unpack_from("<4sHI", archive, 0)
    assert magic == b"AC0S"
    offset = 10
    counts = list(struct.unpack_from(f"<{vocab}I", archive, offset))
    offset += 4 * vocab
    cum = _cum_from_counts(counts)
    dec = IntArithDecoder(archive[offset:])
    return [dec.decode_symbol(cum) for _ in range(n)]


# --------------------------------------------------------- Prequential archive

def _rescale_if_needed(counts: list[int], limit: int = 1 << 20) -> None:
    if sum(counts) >= limit:
        for i in range(len(counts)):
            counts[i] = max(1, counts[i] >> 1)


def encode_prequential(
    symbols: Sequence[int], vocab: int, order: int = 2
) -> tuple[bytes, dict]:
    """Online/prequential integer order-k archive: zero model bytes transmitted.

    Header: magic(4B) + order(1B) + vocab(2B) + n(4B) = 11 bytes.
    Both encoder and decoder start from identical empty integer count tables
    with deterministic Laplace-1 smoothing and apply identical integer
    updates after each symbol.
    """
    t0 = time.perf_counter()
    tables: dict[tuple[int, ...], list[int]] = {}
    ctx: list[int] = []
    enc = IntArithEncoder()
    ideal_bits = 0.0

    for s in symbols:
        key = tuple(ctx[-order:]) if order > 0 else ()
        counts = tables.get(key)
        if counts is None:
            counts = [1] * vocab
            tables[key] = counts
        cum = _cum_from_counts(counts)
        total = cum[-1]
        enc.encode_symbol(cum[s], cum[s + 1], total)
        ideal_bits += -math.log2(counts[s] / total)
        counts[s] += 1
        _rescale_if_needed(counts)
        if order > 0:
            ctx.append(s)

    payload = enc.finish()
    header = struct.pack("<4sBHI", b"ACPQ", order, vocab, len(symbols))
    archive = header + payload
    enc_s = time.perf_counter() - t0
    return archive, {
        "mode": f"prequential_order{order}",
        "n_symbols": len(symbols),
        "vocab": vocab,
        "header_bytes": len(header),
        "predictor_bytes": 0,
        "payload_bytes": len(payload),
        "total_archive_bytes": len(archive),
        "theoretical_bits": round(ideal_bits, 2),
        "actual_payload_bits": len(payload) * 8,
        "actual_total_bits": len(archive) * 8,
        "bpt_payload": round((len(payload) * 8) / max(len(symbols), 1), 4),
        "bpt_total": round((len(archive) * 8) / max(len(symbols), 1), 4),
        "encode_s": round(enc_s, 4),
    }


def decode_prequential(archive: bytes) -> list[int]:
    magic, order, vocab, n = struct.unpack_from("<4sBHI", archive, 0)
    assert magic == b"ACPQ"
    dec = IntArithDecoder(archive[11:])
    tables: dict[tuple[int, ...], list[int]] = {}
    ctx: list[int] = []
    out: list[int] = []
    for _ in range(n):
        key = tuple(ctx[-order:]) if order > 0 else ()
        counts = tables.get(key)
        if counts is None:
            counts = [1] * vocab
            tables[key] = counts
        cum = _cum_from_counts(counts)
        s = dec.decode_symbol(cum)
        out.append(s)
        counts[s] += 1
        _rescale_if_needed(counts)
        if order > 0:
            ctx.append(s)
    return out


def build_math_fixture(n_problems: int = 120, seed: int = 2026) -> tuple[list[int], int]:
    """Deterministic mathematical token fixture using MathTokenizer (V=40)."""
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from llmopt.mathgen.problems import make_dataset
    from llmopt.train.mathnative import MathTokenizer

    tok = MathTokenizer()
    ds = make_dataset(
        n_problems, seed=seed,
        kinds=("differentiate", "integrate", "limit"),
        levels=(1, 2, 3),
    )
    syms: list[int] = []
    for p in ds:
        s = f"{p._expr} => {p.answer}\n"
        try:
            ids = tok.encode(s)
        except ValueError:
            continue
        syms.extend(ids)
    return syms, len(tok.vocab)


def main() -> None:
    syms, vocab = build_math_fixture(n_problems=200, seed=2026)
    raw_bits = len(syms) * math.log2(vocab)
    raw_bytes_fixed = math.ceil(raw_bits / 8)
    raw_bytes_u8 = len(syms)

    results = {
        "fixture": {
            "n_symbols": len(syms),
            "vocab": vocab,
            "raw_bpt": round(math.log2(vocab), 4),
            "raw_bytes_packed_fixed": raw_bytes_fixed,
            "raw_bytes_u8": raw_bytes_u8,
        },
        "runs": [],
    }

    for name, enc_fn, dec_fn in [
        ("static_order0", lambda s, v: encode_static_o0(s, v), decode_static_o0),
        ("prequential_order0", lambda s, v: encode_prequential(s, v, 0), decode_prequential),
        ("prequential_order1", lambda s, v: encode_prequential(s, v, 1), decode_prequential),
        ("prequential_order2", lambda s, v: encode_prequential(s, v, 2), decode_prequential),
        ("prequential_order3", lambda s, v: encode_prequential(s, v, 3), decode_prequential),
    ]:
        archive, meta = enc_fn(syms, vocab)
        t0 = time.perf_counter()
        decoded = dec_fn(archive)
        dec_s = time.perf_counter() - t0
        exact_match = (decoded == syms)
        assert exact_match, f"round-trip mismatch in {name}"
        meta["decode_s"] = round(dec_s, 4)
        meta["exact_round_trip"] = exact_match
        meta["ratio_vs_fixed"] = round(raw_bytes_fixed / meta["total_archive_bytes"], 3)
        meta["ratio_vs_u8"] = round(raw_bytes_u8 / meta["total_archive_bytes"], 3)
        meta["coding_overhead_bits"] = round(
            meta["actual_payload_bits"] - meta["theoretical_bits"], 2
        )
        results["runs"].append(meta)
        print(
            f"[{name:19s}] total={meta['total_archive_bytes']:5d} B "
            f"(hdr={meta['header_bytes']} pred={meta['predictor_bytes']} "
            f"pay={meta['payload_bytes']}) | bpt={meta['bpt_total']:.4f} "
            f"(ideal={meta['theoretical_bits']/len(syms):.4f}, "
            f"ovh={meta['coding_overhead_bits']:+.1f} bits) | "
            f"ratio_fixed={meta['ratio_vs_fixed']:.2f}x | exact={exact_match}"
        )

    out_path = Path("logs/audit_2026_11_30/arithcode_poc.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2))
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
