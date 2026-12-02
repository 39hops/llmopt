"""Self-contained lossless archive for mathematical corpora (MARC v1).

Extends the pure-integer 32-bit Witten-Neal-Cleary arithmetic coder
(IntArithEncoder / IntArithDecoder; zero floating-point operations in the
entropy coder) with:
  - Mode 0 (RAW_PASSTHROUGH): 1-bit incompressible guard (9-byte header +
    verbatim bytes) so random/high-entropy inputs never expand beyond +9 B.
  - Mode 1 (STATIC_BYTE_O0): explicit 256-entry uint32 frequency header +
    order-0 integer arithmetic payload.
  - Mode 2 (MATH_ATOM_LAPLACE): self-describing mined mathematical-atom
    dictionary (base 0..255 raw bytes + up to 128 multi-byte tokens) +
    prequential integer Laplace order-k coder.
  - Mode 3 (MATH_ATOM_PPMC): self-describing mathematical-atom dictionary +
    exact-integer PPM-C (order <= 4) with symbol exclusion.
  - Mode 4 (STRUCT_REWRITE_PPMC): lossless JSONL structural template split +
    intra-row / chain rewrite-conservation reference transform + mined
    mathematical-atom dictionary + exact-integer PPM-C with exclusion.

Zero external dependencies beyond the Python standard library; strictly
separate from model serving.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import struct
import time
from collections import Counter
from typing import Sequence

MAGIC = b"MARC"
MODE_RAW_PASSTHROUGH = 0
MODE_STATIC_BYTE_O0 = 1
MODE_MATH_ATOM_LAPLACE = 2
MODE_MATH_ATOM_PPMC = 3
MODE_STRUCT_REWRITE_PPMC = 4
MODE_SYNTAX_REWRITE_PPMC = 5

PRECISION = 32
FULL = 1 << PRECISION
HALF = FULL >> 1
QUARTER = HALF >> 1
THREE_QUARTER = HALF + QUARTER
MASK = FULL - 1
MAX_TOTAL_FREQ = 1 << 20
MAX_U32 = 0xFFFFFFFF
MAX_STATIC_O0_RAW_LEN = QUARTER - 257
MAX_ORDER = 8
MAX_DICT_ATOMS = 512
DEFAULT_MAX_OUTPUT_BYTES = 256 * 1024 * 1024


# ------------------------------------------------ Pure-integer arithmetic coder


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
    """Exact 32-bit integer arithmetic encoder (zero floating-point ops)."""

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
        if not (0 <= cum_lo < cum_hi <= total < QUARTER):
            raise ValueError(f"invalid interval [{cum_lo}, {cum_hi}) / {total}")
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
    """Exact 32-bit integer arithmetic decoder (zero floating-point ops)."""

    def __init__(self, data: bytes) -> None:
        self.low = 0
        self.high = MASK
        self.br = BitReader(data)
        self.value = 0
        for _ in range(PRECISION):
            self.value = (self.value << 1) | self.br.read_bit()

    def decode_target(self, total: int) -> int:
        if not (0 < total < QUARTER):
            raise ValueError(f"invalid total {total}")
        rng = self.high - self.low + 1
        return ((self.value - self.low + 1) * total - 1) // rng

    def consume_interval(self, cum_lo: int, cum_hi: int, total: int) -> None:
        rng = self.high - self.low + 1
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

    def decode_symbol(self, cum_freqs: Sequence[int]) -> int:
        total = cum_freqs[-1]
        target = self.decode_target(total)
        lo, hi = 0, len(cum_freqs) - 2
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if cum_freqs[mid] <= target:
                lo = mid
            else:
                hi = mid - 1
        self.consume_interval(cum_freqs[lo], cum_freqs[lo + 1], total)
        return lo


def _cum_from_counts(counts: Sequence[int]) -> list[int]:
    cum = [0]
    acc = 0
    for c in counts:
        acc += c
        cum.append(acc)
    return cum


# ---------------------------------------- Self-describing math-atom dictionary

_CANDIDATE_ATOM_RE = re.compile(
    rb'(?:[A-Za-z_][A-Za-z0-9_]*\(|'
    rb'\*\*[0-9]+|\^[0-9]+| := by [A-Za-z_]+|'
    rb'"[A-Za-z_][A-Za-z0-9_-]*": ?|'
    rb'"[A-Za-z_][A-Za-z0-9_-]*"|'
    rb'\x00[\x80-\x8f]|\x00[\x10-\x1f]|'
    rb'\r\n|, |\)\*| \+ | - | = )'
)


class BijectiveMathTokenizer:
    """Lossless byte-grounded tokenizer: 0..255 literal bytes + mined atoms."""

    def __init__(self, atoms: Sequence[bytes] = ()) -> None:
        self.atoms = [bytes(a) for a in atoms]
        for a in self.atoms:
            if not (2 <= len(a) <= 64):
                raise ValueError(f"atom length {len(a)} outside [2, 64]")
        self.vocab_size = 256 + len(self.atoms)
        self._table = [bytes([b]) for b in range(256)] + self.atoms
        # First-byte index sorted longest-first for greedy matching.
        self._by_first: list[list[tuple[bytes, int]]] = [[] for _ in range(256)]
        for idx, atom in enumerate(self.atoms, start=256):
            self._by_first[atom[0]].append((atom, idx))
        for bucket in self._by_first:
            bucket.sort(key=lambda pair: -len(pair[0]))

    @classmethod
    def mine(cls, stream: bytes, max_atoms: int = 96) -> BijectiveMathTokenizer:
        counts: Counter[bytes] = Counter()
        for m in _CANDIDATE_ATOM_RE.finditer(stream):
            tok = m.group(0)
            if 2 <= len(tok) <= 64:
                counts[tok] += 1
        scored: list[tuple[int, bytes]] = []
        for tok, freq in counts.items():
            # Net byte savings must comfortably exceed dictionary header cost.
            savings = freq * (len(tok) - 1) - (len(tok) + 3) * 2
            if freq >= 4 and savings > 16:
                scored.append((savings, tok))
        scored.sort(key=lambda pair: (-pair[0], pair[1]))
        chosen = [tok for _, tok in scored[:max_atoms]]
        return cls(chosen)

    def serialize_dict(self) -> bytes:
        out = bytearray(struct.pack("<H", len(self.atoms)))
        for a in self.atoms:
            out.append(len(a))
            out.extend(a)
        return bytes(out)

    @classmethod
    def deserialize_dict(
        cls, buf: bytes, offset: int = 0
    ) -> tuple[BijectiveMathTokenizer, int]:
        if offset + 2 > len(buf):
            raise ValueError("truncated atom dictionary header")
        (n_atoms,) = struct.unpack_from("<H", buf, offset)
        if n_atoms > MAX_DICT_ATOMS:
            raise ValueError(f"atom dictionary size {n_atoms} exceeds {MAX_DICT_ATOMS}")
        offset += 2
        atoms: list[bytes] = []
        seen: set[bytes] = set()
        for _ in range(n_atoms):
            if offset >= len(buf):
                raise ValueError("truncated atom length")
            ln = buf[offset]
            offset += 1
            if offset + ln > len(buf):
                raise ValueError("truncated atom bytes")
            atom = buf[offset : offset + ln]
            if atom in seen:
                raise ValueError("duplicate atom in dictionary")
            seen.add(atom)
            atoms.append(atom)
            offset += ln
        return cls(atoms), offset

    def encode(self, data: bytes) -> list[int]:
        out: list[int] = []
        n = len(data)
        i = 0
        by_first = self._by_first
        while i < n:
            b = data[i]
            matched = False
            for atom, tid in by_first[b]:
                al = len(atom)
                if i + al <= n and data[i : i + al] == atom:
                    out.append(tid)
                    i += al
                    matched = True
                    break
            if not matched:
                out.append(b)
                i += 1
        return out

    def decode(
        self,
        tokens: Sequence[int],
        max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
    ) -> bytes:
        table = self._table
        vocab = self.vocab_size
        out = bytearray()
        for t in tokens:
            if t < 0 or t >= vocab:
                raise ValueError(f"token id {t} outside [0, {vocab})")
            piece = table[t]
            if len(out) + len(piece) > max_output_bytes:
                raise ValueError(
                    f"decoded token stream exceeds max_output_bytes ({max_output_bytes})"
                )
            out.extend(piece)
        return bytes(out)


# ----------------------------------------- Exact-integer PPM-C with exclusion


class _PPMNode:
    __slots__ = ("counts", "total")

    def __init__(self) -> None:
        self.counts: dict[int, int] = {}
        self.total: int = 0

    def bump(self, sym: int) -> None:
        c = self.counts.get(sym, 0) + 1
        self.counts[sym] = c
        self.total += 1
        if self.total + len(self.counts) >= MAX_TOTAL_FREQ:
            new_total = 0
            for k, v in self.counts.items():
                nv = max(1, v >> 1)
                self.counts[k] = nv
                new_total += nv
            self.total = new_total


def _encode_ppmc_tokens(
    tokens: Sequence[int], vocab: int, max_order: int = 3
) -> tuple[bytes, float]:
    enc = IntArithEncoder()
    ideal_bits = 0.0
    nodes: dict[tuple[int, ...], _PPMNode] = {}
    ctx: list[int] = []

    for s in tokens:
        max_k = min(max_order, len(ctx))
        excluded: set[int] = set()
        encoded = False
        visited: list[tuple[int, ...]] = []

        for k in range(max_k, -1, -1):
            key = tuple(ctx[-k:]) if k > 0 else ()
            visited.append(key)
            node = nodes.get(key)
            if node is None or not node.counts:
                continue
            # Filter out symbols excluded by higher-order contexts.
            active_syms: list[int] = []
            active_cnts: list[int] = []
            act_sum = 0
            for sym in sorted(node.counts):
                if sym not in excluded:
                    c = node.counts[sym]
                    active_syms.append(sym)
                    active_cnts.append(c)
                    act_sum += c
            if not active_syms:
                continue
            esc = len(active_syms)
            total = act_sum + esc
            # Check if s is present at this context order.
            hit_idx = -1
            cum = 0
            for idx, sym in enumerate(active_syms):
                if sym == s:
                    hit_idx = idx
                    break
                cum += active_cnts[idx]
            if hit_idx >= 0:
                cnt = active_cnts[hit_idx]
                enc.encode_symbol(cum, cum + cnt, total)
                ideal_bits += -math.log2(cnt / total)
                encoded = True
                break
            # Escape to lower order and exclude all active symbols.
            enc.encode_symbol(act_sum, total, total)
            ideal_bits += -math.log2(esc / total)
            excluded.update(active_syms)

        if not encoded:
            # Order -1: uniform over remaining unexcluded symbols.
            rem_count = vocab - len(excluded)
            rank = 0
            for u in range(s):
                if u not in excluded:
                    rank += 1
            enc.encode_symbol(rank, rank + 1, rem_count)
            ideal_bits += math.log2(rem_count)

        # Deterministic update along all visited contexts (up to matched order).
        for key in visited:
            node = nodes.get(key)
            if node is None:
                node = _PPMNode()
                nodes[key] = node
            node.bump(s)

        ctx.append(s)
        if len(ctx) > max_order * 2 and max_order > 0:
            ctx = ctx[-max_order:]

    return enc.finish(), ideal_bits


def _decode_ppmc_tokens(
    payload: bytes, n_tokens: int, vocab: int, max_order: int = 3
) -> list[int]:
    dec = IntArithDecoder(payload)
    nodes: dict[tuple[int, ...], _PPMNode] = {}
    ctx: list[int] = []
    out: list[int] = []

    for _ in range(n_tokens):
        max_k = min(max_order, len(ctx))
        excluded: set[int] = set()
        decoded_sym = -1
        visited: list[tuple[int, ...]] = []

        for k in range(max_k, -1, -1):
            key = tuple(ctx[-k:]) if k > 0 else ()
            visited.append(key)
            node = nodes.get(key)
            if node is None or not node.counts:
                continue
            active_syms: list[int] = []
            active_cnts: list[int] = []
            act_sum = 0
            for sym in sorted(node.counts):
                if sym not in excluded:
                    c = node.counts[sym]
                    active_syms.append(sym)
                    active_cnts.append(c)
                    act_sum += c
            if not active_syms:
                continue
            esc = len(active_syms)
            total = act_sum + esc
            target = dec.decode_target(total)
            if target < act_sum:
                cum = 0
                for sym, cnt in zip(active_syms, active_cnts):
                    if cum + cnt > target:
                        dec.consume_interval(cum, cum + cnt, total)
                        decoded_sym = sym
                        break
                    cum += cnt
                break
            dec.consume_interval(act_sum, total, total)
            excluded.update(active_syms)

        if decoded_sym < 0:
            rem_count = vocab - len(excluded)
            rank = dec.decode_target(rem_count)
            dec.consume_interval(rank, rank + 1, rem_count)
            seen = 0
            for u in range(vocab):
                if u not in excluded:
                    if seen == rank:
                        decoded_sym = u
                        break
                    seen += 1

        out.append(decoded_sym)
        for key in visited:
            node = nodes.get(key)
            if node is None:
                node = _PPMNode()
                nodes[key] = node
            node.bump(decoded_sym)

        ctx.append(decoded_sym)
        if len(ctx) > max_order * 2 and max_order > 0:
            ctx = ctx[-max_order:]

    return out


# ----------------------- Lossless JSONL template + rewrite-reference transform


def _scan_json_value_end(line: bytes, pos: int) -> int:
    """Return end offset of the JSON value starting at line[pos], or -1."""
    n = len(line)
    if pos >= n:
        return -1
    b = line[pos]
    if b == ord('"'):
        i = pos + 1
        while i < n:
            c = line[i]
            if c == ord("\\"):
                i += 2
                continue
            if c == ord('"'):
                return i + 1
            i += 1
        return -1
    if b in (ord("["), ord("{")):
        open_b = b
        close_b = ord("]") if b == ord("[") else ord("}")
        depth = 0
        in_str = False
        i = pos
        while i < n:
            c = line[i]
            if in_str:
                if c == ord("\\"):
                    i += 2
                    continue
                if c == ord('"'):
                    in_str = False
            else:
                if c == ord('"'):
                    in_str = True
                elif c == open_b:
                    depth += 1
                elif c == close_b:
                    depth -= 1
                    if depth == 0:
                        return i + 1
            i += 1
        return -1
    # Primitive: number, true, false, null
    i = pos
    while i < n and line[i] not in b",}\r\n ":
        i += 1
    return i if i > pos else -1


def _parse_jsonl_row_spans(line: bytes) -> tuple[list[bytes], list[bytes]] | None:
    """Split a flat JSON object line into (seps[C+1], vals[C]) with exact
    byte conservation: seps[0] + vals[0] + ... + vals[C-1] + seps[C] == line.
    """
    n = len(line)
    i = 0
    while i < n and line[i] in b" \t":
        i += 1
    if i >= n or line[i] != ord("{"):
        return None
    i += 1
    seps: list[bytes] = []
    vals: list[bytes] = []
    last_end = 0

    while i < n:
        while i < n and line[i] in b" \t":
            i += 1
        if i < n and line[i] == ord("}"):
            break
        if i >= n or line[i] != ord('"'):
            return None
        key_end = _scan_json_value_end(line, i)
        if key_end < 0:
            return None
        i = key_end
        while i < n and line[i] in b" \t":
            i += 1
        if i >= n or line[i] != ord(":"):
            return None
        i += 1
        while i < n and line[i] in b" \t":
            i += 1
        val_start = i
        val_end = _scan_json_value_end(line, val_start)
        if val_end < 0:
            return None
        seps.append(line[last_end:val_start])
        vals.append(line[val_start:val_end])
        last_end = val_end
        i = val_end
        while i < n and line[i] in b" \t":
            i += 1
        if i < n and line[i] == ord(","):
            i += 1
        elif i < n and line[i] == ord("}"):
            break
        else:
            return None

    if not vals:
        return None
    seps.append(line[last_end:])
    # Verify exact byte identity.
    rebuilt = bytearray(seps[0])
    for v, s in zip(vals, seps[1:]):
        rebuilt.extend(v)
        rebuilt.extend(s)
    if bytes(rebuilt) != line:
        return None
    return seps, vals


def _candidate_refs(
    grid: list[list[bytes]], r: int, c: int, n_cols: int
) -> list[bytes]:
    refs: list[bytes] = []
    # 1) Earlier columns in the same row (captures lhs->rhs, cur->nxt, state->moves)
    for prev_c in range(c - 1, -1, -1):
        v = grid[r][prev_c]
        if v and v not in refs:
            refs.append(v)
            if len(refs) >= 12:
                break
    # 2) Chain transition: previous row's next column (cur[r] == nxt[r-1])
    if r > 0 and c + 1 < n_cols:
        v = grid[r - 1][c + 1]
        if v and v not in refs and len(refs) < 15:
            refs.append(v)
    # 3) Previous row's same column (constant source/verdict/level/series prefix)
    if r > 0:
        v = grid[r - 1][c]
        if v and v not in refs and len(refs) < 15:
            refs.append(v)
    return refs


def _encode_cell_with_refs(
    val: bytes, refs: list[bytes], copy_params: bytearray
) -> bytes:
    out = bytearray()
    # Exact full-cell match (>= 2 bytes: e.g. nxt[r] == cur[r+1] or repeated metadata).
    if len(val) >= 2:
        for k, ref in enumerate(refs):
            if val == ref:
                out.append(0x00)
                out.append(0x80 | k)
                return bytes(out)

    # Long conserved subtree copy (ln >= 24 bytes); (off, ln) go to side-channel
    # copy_params so numeric offsets never pollute the PPM-C Markov context!
    anchors: dict[bytes, tuple[int, int]] = {}
    if len(val) >= 24:
        for k, ref in enumerate(refs):
            lim = min(len(ref), 255)
            for off in range(lim - 23):
                gram = ref[off : off + 12]
                if gram not in anchors:
                    anchors[gram] = (k, off)

    n = len(val)
    i = 0
    while i < n:
        if anchors and i + 24 <= n:
            hit = anchors.get(val[i : i + 12])
            if hit is not None:
                k, off = hit
                ref = refs[k]
                max_ln = min(255, n - i, len(ref) - off)
                ln = 12
                while ln < max_ln and val[i + ln] == ref[off + ln]:
                    ln += 1
                if ln >= 24:
                    out.append(0x00)
                    out.append(0x10 | k)
                    copy_params.append(off)
                    copy_params.append(ln)
                    i += ln
                    continue
        b = val[i]
        if b in (0x00, 0x01, 0x02):
            out.append(0x00)
            out.append(b)
        else:
            out.append(b)
        i += 1
    return bytes(out)


def _try_pack_structured_jsonl(raw: bytes) -> tuple[bytes, bytes] | None:
    """Return (schema_header, transformed_stream) if raw is a uniform-template
    JSONL corpus (>= 4 rows), else None.
    """
    if not raw:
        return None
    lines = raw.splitlines(keepends=True)
    if len(lines) < 4:
        return None
    first = _parse_jsonl_row_spans(lines[0])
    if first is None:
        return None
    seps, first_vals = first
    n_cols = len(first_vals)
    if n_cols > 64:
        return None

    grid: list[list[bytes]] = [first_vals]
    # Allow final line to differ ONLY in trailing newline presence; store exact tail_sep.
    last_sep_override: bytes | None = None
    for idx in range(1, len(lines)):
        parsed = _parse_jsonl_row_spans(lines[idx])
        if parsed is None:
            return None
        r_seps, r_vals = parsed
        if len(r_vals) != n_cols or r_seps[:-1] != seps[:-1]:
            return None
        if r_seps[-1] != seps[-1]:
            if idx == len(lines) - 1:
                last_sep_override = r_seps[-1]
            else:
                return None
        grid.append(r_vals)

    n_rows = len(grid)
    # Encode column-major so homogeneous columns share local PPM context, EXCEPT
    # _candidate_refs uses (r, prev_c < c) and (r - 1, c / c + 1) — wait:
    # column-major order decodes column 0 for ALL rows 0..N-1, then column 1 for
    # ALL rows 0..N-1! Wait: at (r, c), prev_c < c is ALREADY decoded for ALL rows,
    # (r - 1, c) is ALREADY decoded in the current column, AND what about
    # (r - 1, c + 1)? In column-major order, column c + 1 has NOT been decoded yet!
    # Instead, if we check BOTH (r + 1, prev_c) and (r - 1, prev_c):
    # cur is column 0 and nxt is column 1! So nxt[r - 1] == cur[r] means
    # when encoding nxt[r - 1] (in column 1!), cur[r] (in column 0, ALREADY
    # DECODED!) IS IDENTICAL TO nxt[r - 1]!!
    # Let's verify that! Column 0 (cur) is decoded for ALL rows 0..N-1 FIRST;
    # then when decoding Column 1 (nxt) at row r, BOTH cur[r] AND cur[r + 1]
    # are ALREADY DECODED in Column 0!!
    col_stream = bytearray()
    copy_params = bytearray()
    for c in range(n_cols):
        for r in range(n_rows):
            refs: list[bytes] = []
            # Next row's earlier columns (catches nxt[r] == cur[r + 1]!)
            if r + 1 < n_rows:
                for prev_c in range(c):
                    v = grid[r + 1][prev_c]
                    if v and v not in refs and len(refs) < 15:
                        refs.append(v)
            # Same row's earlier columns (catches cur[r] -> nxt[r], lhs -> rhs -> lean)
            for prev_c in range(c - 1, -1, -1):
                v = grid[r][prev_c]
                if v and v not in refs and len(refs) < 15:
                    refs.append(v)
            # Previous row's same column (catches repeated metadata / series prefixes)
            if r > 0:
                v = grid[r - 1][c]
                if v and v not in refs and len(refs) < 15:
                    refs.append(v)
            col_stream.extend(_encode_cell_with_refs(grid[r][c], refs, copy_params))
            col_stream.append(0x01)  # end of cell
        col_stream.append(0x02)  # end of column

    schema = bytearray(struct.pack("<IB", n_rows, n_cols))
    for s in seps:
        if len(s) > 65535:
            return None
        schema.extend(struct.pack("<H", len(s)))
        schema.extend(s)
    if last_sep_override is not None:
        schema.append(1)
        schema.extend(struct.pack("<H", len(last_sep_override)))
        schema.extend(last_sep_override)
    else:
        schema.append(0)
    schema.extend(struct.pack("<I", len(copy_params)))
    schema.extend(copy_params)

    return bytes(schema), bytes(col_stream)


def _parse_schema_header(
    buf: bytes, offset: int, raw_len: int, allow_odd_cp: bool = False
) -> tuple[int, int, list[bytes], bytes | None, bytes, int]:
    if offset + 5 > len(buf):
        raise ValueError("truncated structured schema header")
    n_rows, n_cols = struct.unpack_from("<IB", buf, offset)
    offset += 5
    if n_rows < 4 or n_rows > raw_len:
        raise ValueError(f"invalid structured row count {n_rows} for raw_len {raw_len}")
    if not (1 <= n_cols <= 64):
        raise ValueError(f"invalid structured column count {n_cols}")
    seps: list[bytes] = []
    for _ in range(n_cols + 1):
        if offset + 2 > len(buf):
            raise ValueError("truncated separator length in structured schema")
        (slen,) = struct.unpack_from("<H", buf, offset)
        offset += 2
        if offset + slen > len(buf):
            raise ValueError("truncated separator bytes in structured schema")
        seps.append(buf[offset : offset + slen])
        offset += slen
    if offset >= len(buf):
        raise ValueError("truncated override flag in structured schema")
    has_override = buf[offset]
    offset += 1
    if has_override not in (0, 1):
        raise ValueError(f"invalid has_override flag {has_override}")
    last_sep_override: bytes | None = None
    if has_override:
        if offset + 2 > len(buf):
            raise ValueError("truncated override length in structured schema")
        (olen,) = struct.unpack_from("<H", buf, offset)
        offset += 2
        if offset + olen > len(buf):
            raise ValueError("truncated override bytes in structured schema")
        last_sep_override = buf[offset : offset + olen]
        offset += olen
    if offset + 4 > len(buf):
        raise ValueError("truncated copy_params length in structured schema")
    (cp_len,) = struct.unpack_from("<I", buf, offset)
    offset += 4
    if (not allow_odd_cp and cp_len % 2 != 0) or cp_len > 2 * raw_len:
        raise ValueError(f"invalid copy_params length {cp_len}")
    if offset + cp_len > len(buf):
        raise ValueError("truncated copy_params bytes in structured schema")
    copy_params = buf[offset : offset + cp_len]
    offset += cp_len
    return n_rows, n_cols, seps, last_sep_override, copy_params, offset


def _unpack_structured_jsonl(
    schema_and_rest: bytes,
    offset: int,
    col_stream: bytes,
    raw_len: int,
) -> tuple[bytes, int]:
    n_rows, n_cols, seps, last_sep_override, copy_params, offset = _parse_schema_header(
        schema_and_rest, offset, raw_len
    )
    cp_idx = 0

    grid: list[list[bytes]] = [[b""] * n_cols for _ in range(n_rows)]
    idx = 0
    n_stream = len(col_stream)
    total_cell_bytes = 0
    for c in range(n_cols):
        for r in range(n_rows):
            refs: list[bytes] = []
            if r + 1 < n_rows:
                for prev_c in range(c):
                    v = grid[r + 1][prev_c]
                    if v and v not in refs and len(refs) < 15:
                        refs.append(v)
            for prev_c in range(c - 1, -1, -1):
                v = grid[r][prev_c]
                if v and v not in refs and len(refs) < 15:
                    refs.append(v)
            if r > 0:
                v = grid[r - 1][c]
                if v and v not in refs and len(refs) < 15:
                    refs.append(v)
            cell = bytearray()
            terminated = False
            while idx < n_stream:
                b = col_stream[idx]
                idx += 1
                if b == 0x01:
                    terminated = True
                    break
                if b == 0x00:
                    if idx >= n_stream:
                        raise ValueError("truncated escape tag in structured stream")
                    tag = col_stream[idx]
                    idx += 1
                    if tag in (0x00, 0x01, 0x02):
                        cell.append(tag)
                    elif 0x80 <= tag <= 0x8F:
                        ref_idx = tag & 0x0F
                        if ref_idx >= len(refs):
                            raise ValueError(
                                f"full-cell ref index {ref_idx} >= {len(refs)}"
                            )
                        cell.extend(refs[ref_idx])
                    elif 0x10 <= tag <= 0x1F:
                        ref_idx = tag & 0x0F
                        if ref_idx >= len(refs):
                            raise ValueError(
                                f"span-copy ref index {ref_idx} >= {len(refs)}"
                            )
                        if cp_idx + 2 > len(copy_params):
                            raise ValueError("copy_params underflow in structured stream")
                        off = copy_params[cp_idx]
                        ln = copy_params[cp_idx + 1]
                        cp_idx += 2
                        ref = refs[ref_idx]
                        if ln == 0 or off + ln > len(ref):
                            raise ValueError(
                                f"out-of-bounds span copy ({off}, {ln}) on ref len {len(ref)}"
                            )
                        cell.extend(ref[off : off + ln])
                    else:
                        raise ValueError(f"unknown escape tag {tag:#x}")
                else:
                    if b == 0x02:
                        raise ValueError("unexpected column terminator inside cell")
                    cell.append(b)
                if total_cell_bytes + len(cell) > raw_len:
                    raise ValueError("decoded cell bytes exceed declared raw_len")
            if not terminated:
                raise ValueError("unterminated cell in structured stream")
            total_cell_bytes += len(cell)
            grid[r][c] = bytes(cell)
        if idx >= n_stream or col_stream[idx] != 0x02:
            raise ValueError("missing column terminator in structured stream")
        idx += 1

    if idx != n_stream:
        raise ValueError("unconsumed trailing bytes in structured stream")
    if cp_idx != len(copy_params):
        raise ValueError("unconsumed copy_params bytes in structured stream")

    out = bytearray()
    for r in range(n_rows):
        out.extend(seps[0])
        for c in range(n_cols - 1):
            out.extend(grid[r][c])
            out.extend(seps[c + 1])
        out.extend(grid[r][n_cols - 1])
        if r == n_rows - 1 and last_sep_override is not None:
            out.extend(last_sep_override)
        else:
            out.extend(seps[n_cols])
        if len(out) > raw_len:
            raise ValueError("reconstructed structured output exceeds declared raw_len")
    return bytes(out), offset


# ------------- Mode 5: Cross-Grammar Lean Projection + Multi-Row Cell History

_SEP_KEY_RE = re.compile(rb'"([^"\\]+)"\s*:\s*$')
_NEG_POW_RE = re.compile(r"([A-Za-z0-9_]+|\([^()]+\))\^-([0-9]+)")
_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_DIST_SCALAR_RE = re.compile(r"\b(\d+)\*\(([A-Za-z_0-9]+)\s*([+-])\s*(\d+)\)")
_DENOM_RE = re.compile(r"/(\([^()]+\)|[A-Za-z_][A-Za-z0-9_]*(?:\^[0-9]+)?)")


def _extract_schema_keys(seps: Sequence[bytes]) -> list[str]:
    keys: list[str] = []
    for s in seps[:-1]:
        m = _SEP_KEY_RE.search(s)
        keys.append(m.group(1).decode("utf-8", errors="replace") if m else "")
    return keys


def _syntax_col_order(keys: Sequence[str]) -> list[int]:
    n_cols = len(keys)
    if "lean" in keys:
        c_lean = keys.index("lean")
        return [c for c in range(n_cols) if c != c_lean] + [c_lean]
    return list(range(n_cols))


def _canon_poly_expr(expr_s: str) -> str:
    s = _DIST_SCALAR_RE.sub(
        lambda m: f"({m.group(1)}*{m.group(2)} {m.group(3)} {int(m.group(1)) * int(m.group(4))})",
        expr_s,
    )
    # Split top-level '+' summands (depth 0, not preceded by unary/minus).
    parts: list[str] = []
    depth = 0
    start = 0
    i = 0
    n = len(s)
    while i < n:
        ch = s[i]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth = max(0, depth - 1)
        elif depth == 0 and s[i : i + 3] == " + ":
            parts.append(s[start:i])
            start = i + 3
            i += 3
            continue
        elif depth == 0 and s[i : i + 3] == " - ":
            # Keep subtraction chains intact so signs are never mis-ordered.
            return s
        i += 1
    parts.append(s[start:])
    if len(parts) <= 1:
        return s
    parts.sort(key=lambda t: (t.lstrip("-").isdigit(), t))
    return " + ".join(parts)


def _translate_to_lean_expr(expr_s: str, atom_items: Sequence[tuple[str, str]]) -> str:
    s = expr_s
    for aname, aexpr in atom_items:
        s = s.replace(aexpr, aname)
    s = s.replace("**", "^")
    s = _NEG_POW_RE.sub(
        lambda m: f"1/{m.group(1)}"
        if m.group(2) == "1"
        else f"1/{m.group(1)}^{m.group(2)}",
        s,
    )
    return s


def _predict_lean_json_cells(
    lhs_b: bytes, rhs_b: bytes, tactic_b: bytes, atoms_b: bytes
) -> tuple[bytes, bytes] | None:
    try:
        lhs = json.loads(lhs_b)
        rhs = json.loads(rhs_b)
        tactic = json.loads(tactic_b)
        atoms = json.loads(atoms_b)
    except Exception:
        return None
    if not (
        isinstance(lhs, str)
        and isinstance(rhs, str)
        and isinstance(tactic, str)
        and isinstance(atoms, dict)
    ):
        return None
    atom_items: list[tuple[str, str]] = []
    atom_names: list[str] = []
    for k, v in atoms.items():
        if not (isinstance(k, str) and isinstance(v, str)):
            return None
        atom_names.append(k)
        atom_items.append((k, v))
    atom_items_longest = sorted(atom_items, key=lambda kv: -len(kv[1]))

    lhs_p = _translate_to_lean_expr(lhs, atom_items_longest)
    rhs_p = _translate_to_lean_expr(rhs, atom_items_longest)

    atom_set = set(atom_names)
    free_syms: set[str] = set()
    for expr_s in (lhs_p, rhs_p):
        for m in _IDENT_RE.finditer(expr_s):
            ident = m.group(0)
            end = m.end()
            if end < len(expr_s) and expr_s[end] == "(":
                continue
            if ident not in atom_set:
                free_syms.add(ident)
    # Also scan inside atom expressions for free variable names (e.g. x inside cos(x))
    for _, aexpr in atom_items:
        for m in _IDENT_RE.finditer(aexpr):
            ident = m.group(0)
            end = m.end()
            if end < len(aexpr) and aexpr[end] == "(":
                continue
            if ident not in atom_set:
                free_syms.add(ident)

    vars_list = atom_names + sorted(free_syms)
    if not vars_list:
        vars_list = ["x"]
    vars_str = " ".join(vars_list)

    hyps = ""
    if (
        "field_simp" in tactic
        or "ring_nf at *" in tactic
        or "div_eq_div_iff" in tactic
    ):
        dens: list[str] = []
        for expr_s in (lhs_p, rhs_p):
            for dm in _DENOM_RE.finditer(expr_s):
                d = dm.group(1)
                if d.startswith("(") and d.endswith(")"):
                    d = d[1:-1]
                if not d.isdigit() and d not in dens:
                    dens.append(d)
        hyps = "".join(f" (h{i + 1} : {d} ≠ 0)" for i, d in enumerate(dens))

    raw_stmt = f"example ({vars_str} : ℝ){hyps} : {lhs_p} = {rhs_p} := by {tactic}"
    canon_lhs = _canon_poly_expr(lhs_p)
    canon_rhs = _canon_poly_expr(rhs_p)
    canon_stmt = (
        f"example ({vars_str} : ℝ){hyps} : {canon_lhs} = {canon_rhs} := by {tactic}"
    )
    return (
        json.dumps(raw_stmt, ensure_ascii=False).encode("utf-8"),
        json.dumps(canon_stmt, ensure_ascii=False).encode("utf-8"),
    )


def _lcp_lcs(val: bytes, pred: bytes) -> tuple[int, int]:
    max_p = min(255, len(val), len(pred))
    lcp = 0
    while lcp < max_p and val[lcp] == pred[lcp]:
        lcp += 1
    max_s = min(255, len(val) - lcp, len(pred) - lcp)
    lcs = 0
    while lcs < max_s and val[len(val) - 1 - lcs] == pred[len(pred) - 1 - lcs]:
        lcs += 1
    return lcp, lcs


def _escape_literal_bytes(data: bytes, out: bytearray) -> None:
    for b in data:
        if b <= 0x02:
            out.append(0x00)
            out.append(b)
        else:
            out.append(b)


def _encode_cell_mode5(
    val: bytes,
    refs: list[bytes],
    col_hist: list[bytes],
    col_hist_idx: dict[bytes, int],
    pred_pair: tuple[bytes, bytes] | None,
    copy_params: bytearray,
) -> bytes:
    out = bytearray()
    # 1) Exact full-cell match in local refs (0 side-channel bytes)
    if len(val) >= 2:
        for k, ref in enumerate(refs):
            if val == ref:
                out.append(0x00)
                out.append(0x80 | k)
                return bytes(out)

    # 2) Multi-row exact cell history match (1 side-channel byte)
    if len(val) >= 3:
        h_idx = col_hist_idx.get(val)
        if h_idx is not None:
            out.append(0x00)
            out.append(0x03)
            copy_params.append(h_idx)
            return bytes(out)

    # 3) Cross-grammar LCP+LCS surround patch on predicted Lean statement (2 side-channel bytes)
    if pred_pair is not None and len(val) >= 20:
        p0, p1 = pred_pair
        lcp0, lcs0 = _lcp_lcs(val, p0)
        lcp1, lcs1 = _lcp_lcs(val, p1)
        if max(lcp0 + lcs0, lcp1 + lcs1) >= 24:
            if lcp1 + lcs1 > lcp0 + lcs0:
                tag, lcp, lcs = 0x05, lcp1, lcs1
            else:
                tag, lcp, lcs = 0x04, lcp0, lcs0
            out.append(0x00)
            out.append(tag)
            copy_params.append(lcp)
            copy_params.append(lcs)
            mid_end = len(val) - lcs if lcs > 0 else len(val)
            _escape_literal_bytes(val[lcp:mid_end], out)
            return bytes(out)

    # 4) Mode 4 subtree copy + literal escape fallback
    return _encode_cell_with_refs(val, refs, copy_params)


def _build_mode5_refs(
    grid: list[list[bytes]],
    r: int,
    c: int,
    decoded_cols: Sequence[int],
    matched_prev_row: int,
    pred_pair: tuple[bytes, bytes] | None,
) -> list[bytes]:
    refs: list[bytes] = []

    def _add(v: bytes) -> None:
        if v and v not in refs and len(refs) < 15:
            refs.append(v)

    if pred_pair is not None:
        _add(pred_pair[0])
        _add(pred_pair[1])
    if matched_prev_row >= 0:
        _add(grid[matched_prev_row][c])
    if r + 1 < len(grid):
        for prev_c in decoded_cols:
            _add(grid[r + 1][prev_c])
    for prev_c in reversed(decoded_cols):
        _add(grid[r][prev_c])
    if r > 0:
        _add(grid[r - 1][c])
    return refs


def _try_pack_syntax_jsonl(raw: bytes) -> tuple[bytes, bytes, dict] | None:
    if not raw:
        return None
    lines = raw.splitlines(keepends=True)
    if len(lines) < 4:
        return None
    first = _parse_jsonl_row_spans(lines[0])
    if first is None:
        return None
    seps, first_vals = first
    n_cols = len(first_vals)
    if not (1 <= n_cols <= 64):
        return None

    grid: list[list[bytes]] = [first_vals]
    last_sep_override: bytes | None = None
    for idx in range(1, len(lines)):
        parsed = _parse_jsonl_row_spans(lines[idx])
        if parsed is None:
            return None
        r_seps, r_vals = parsed
        if len(r_vals) != n_cols or r_seps[:-1] != seps[:-1]:
            return None
        if r_seps[-1] != seps[-1]:
            if idx == len(lines) - 1:
                last_sep_override = r_seps[-1]
            else:
                return None
        grid.append(r_vals)

    for s in seps:
        if len(s) > 65535:
            return None
    if last_sep_override is not None and len(last_sep_override) > 65535:
        return None

    n_rows = len(grid)
    keys = _extract_schema_keys(seps)
    col_order = _syntax_col_order(keys)
    has_lean_proj = all(k in keys for k in ("lhs", "rhs", "lean", "tactic", "atoms"))
    idx_lhs = keys.index("lhs") if "lhs" in keys else (1 if n_cols > 1 else 0)
    idx_rhs = keys.index("rhs") if "rhs" in keys else -1
    idx_lean = keys.index("lean") if "lean" in keys else -1
    idx_tactic = keys.index("tactic") if "tactic" in keys else -1
    idx_atoms = keys.index("atoms") if "atoms" in keys else -1

    col_stream = bytearray()
    copy_params = bytearray()
    decoded_cols: list[int] = []
    matched_row_by_r = [-1] * n_rows
    stats = {
        "lean_exact_raw_hits": 0,
        "lean_exact_canon_hits": 0,
        "lean_surround_patches": 0,
        "history_cell_hits": 0,
    }

    for step_idx, c in enumerate(col_order):
        col_hist: list[bytes] = []
        col_hist_idx: dict[bytes, int] = {}
        seen_row_for_cell: dict[bytes, int] = {}

        for r in range(n_rows):
            pred_pair: tuple[bytes, bytes] | None = None
            if has_lean_proj and c == idx_lean:
                pred_pair = _predict_lean_json_cells(
                    grid[r][idx_lhs],
                    grid[r][idx_rhs],
                    grid[r][idx_tactic],
                    grid[r][idx_atoms],
                )
            refs = _build_mode5_refs(
                grid, r, c, decoded_cols, matched_row_by_r[r], pred_pair
            )
            val = grid[r][c]
            enc_cell = _encode_cell_mode5(
                val, refs, col_hist, col_hist_idx, pred_pair, copy_params
            )
            if has_lean_proj and c == idx_lean and pred_pair is not None:
                if enc_cell == b"\x00\x80" and refs and refs[0] == pred_pair[0]:
                    stats["lean_exact_raw_hits"] += 1
                elif (
                    len(enc_cell) == 2
                    and enc_cell[0] == 0x00
                    and (enc_cell[1] & 0xF0) == 0x80
                    and (enc_cell[1] & 0x0F) < len(refs)
                    and refs[enc_cell[1] & 0x0F] == pred_pair[1]
                ):
                    stats["lean_exact_canon_hits"] += 1
                elif len(enc_cell) >= 2 and enc_cell[0] == 0x00 and enc_cell[1] in (0x04, 0x05):
                    stats["lean_surround_patches"] += 1
            if enc_cell == b"\x00\x03":
                stats["history_cell_hits"] += 1

            col_stream.extend(enc_cell)
            col_stream.append(0x01)

            if val and val not in col_hist_idx and len(col_hist) < 255:
                col_hist_idx[val] = len(col_hist)
                col_hist.append(val)
            if c == idx_lhs:
                prev_r = seen_row_for_cell.get(val, -1)
                if prev_r >= 0:
                    matched_row_by_r[r] = prev_r
                seen_row_for_cell[val] = r

        col_stream.append(0x02)
        decoded_cols.append(c)

    schema = bytearray(struct.pack("<IB", n_rows, n_cols))
    for s in seps:
        schema.extend(struct.pack("<H", len(s)))
        schema.extend(s)
    if last_sep_override is not None:
        schema.append(1)
        schema.extend(struct.pack("<H", len(last_sep_override)))
        schema.extend(last_sep_override)
    else:
        schema.append(0)
    schema.extend(struct.pack("<I", len(copy_params)))
    schema.extend(copy_params)
    return bytes(schema), bytes(col_stream), stats


def _unpack_syntax_jsonl(
    schema_and_rest: bytes,
    offset: int,
    col_stream: bytes,
    raw_len: int,
) -> tuple[bytes, int]:
    n_rows, n_cols, seps, last_sep_override, copy_params, offset = _parse_schema_header(
        schema_and_rest, offset, raw_len, allow_odd_cp=True
    )
    keys = _extract_schema_keys(seps)
    col_order = _syntax_col_order(keys)
    has_lean_proj = all(k in keys for k in ("lhs", "rhs", "lean", "tactic", "atoms"))
    idx_lhs = keys.index("lhs") if "lhs" in keys else (1 if n_cols > 1 else 0)
    idx_rhs = keys.index("rhs") if "rhs" in keys else -1
    idx_lean = keys.index("lean") if "lean" in keys else -1
    idx_tactic = keys.index("tactic") if "tactic" in keys else -1
    idx_atoms = keys.index("atoms") if "atoms" in keys else -1

    grid: list[list[bytes]] = [[b""] * n_cols for _ in range(n_rows)]
    decoded_cols: list[int] = []
    matched_row_by_r = [-1] * n_rows

    idx = 0
    cp_idx = 0
    n_stream = len(col_stream)
    total_cell_bytes = 0

    for c in col_order:
        col_hist: list[bytes] = []
        col_hist_set: set[bytes] = set()
        seen_row_for_cell: dict[bytes, int] = {}
        col_arena = bytearray()

        for r in range(n_rows):
            pred_pair: tuple[bytes, bytes] | None = None
            if has_lean_proj and c == idx_lean:
                pred_pair = _predict_lean_json_cells(
                    grid[r][idx_lhs],
                    grid[r][idx_rhs],
                    grid[r][idx_tactic],
                    grid[r][idx_atoms],
                )
            refs = _build_mode5_refs(
                grid, r, c, decoded_cols, matched_row_by_r[r], pred_pair
            )
            cell = bytearray()
            terminated = False
            surround_target: tuple[bytes, int, int] | None = None
            committed_len = len(col_arena)

            while idx < n_stream:
                b = col_stream[idx]
                idx += 1
                if b == 0x01:
                    terminated = True
                    break
                if b == 0x00:
                    if idx >= n_stream:
                        raise ValueError("truncated escape tag in Mode 5 stream")
                    tag = col_stream[idx]
                    idx += 1
                    if tag in (0x00, 0x01, 0x02):
                        cell.append(tag)
                    elif tag == 0x03:
                        if cp_idx >= len(copy_params):
                            raise ValueError("copy_params underflow on Mode 5 history ref")
                        h_idx = copy_params[cp_idx]
                        cp_idx += 1
                        if h_idx >= len(col_hist):
                            raise ValueError(
                                f"Mode 5 history ref {h_idx} >= {len(col_hist)}"
                            )
                        cell.extend(col_hist[h_idx])
                    elif tag in (0x04, 0x05):
                        if pred_pair is None or len(cell) > 0 or surround_target is not None:
                            raise ValueError("invalid Mode 5 surround patch placement")
                        if cp_idx + 2 > len(copy_params):
                            raise ValueError("copy_params underflow on Mode 5 surround patch")
                        lcp = copy_params[cp_idx]
                        lcs = copy_params[cp_idx + 1]
                        cp_idx += 2
                        pred_b = pred_pair[0] if tag == 0x04 else pred_pair[1]
                        if lcp + lcs > len(pred_b):
                            raise ValueError("Mode 5 surround (lcp + lcs) exceeds predictor")
                        surround_target = (pred_b, lcp, lcs)
                    elif tag == 0x06:
                        if cp_idx + 3 > len(copy_params):
                            raise ValueError(
                                "copy_params underflow on Mode 5 long subtree"
                            )
                        back_dist = int.from_bytes(
                            copy_params[cp_idx : cp_idx + 2], "little"
                        )
                        ln = copy_params[cp_idx + 2]
                        cp_idx += 3
                        if (
                            ln == 0
                            or back_dist == 0
                            or back_dist > committed_len
                            or back_dist < ln
                        ):
                            raise ValueError(
                                "out-of-bounds Mode 5 long subtree copy"
                            )
                        src_off = committed_len - back_dist
                        cell.extend(col_arena[src_off : src_off + ln])
                    elif 0x80 <= tag <= 0x8F:
                        ref_idx = tag & 0x0F
                        if ref_idx >= len(refs):
                            raise ValueError(
                                f"Mode 5 full-cell ref {ref_idx} >= {len(refs)}"
                            )
                        cell.extend(refs[ref_idx])
                    elif 0x10 <= tag <= 0x1F:
                        ref_idx = tag & 0x0F
                        if ref_idx >= len(refs):
                            raise ValueError(
                                f"Mode 5 span ref {ref_idx} >= {len(refs)}"
                            )
                        if cp_idx + 2 > len(copy_params):
                            raise ValueError("copy_params underflow on Mode 5 span copy")
                        off = copy_params[cp_idx]
                        ln = copy_params[cp_idx + 1]
                        cp_idx += 2
                        ref = refs[ref_idx]
                        if ln == 0 or off + ln > len(ref):
                            raise ValueError("out-of-bounds Mode 5 span copy")
                        cell.extend(ref[off : off + ln])
                    else:
                        raise ValueError(f"unknown Mode 5 escape tag {tag:#x}")
                else:
                    if b == 0x02:
                        raise ValueError("unexpected column terminator inside Mode 5 cell")
                    cell.append(b)
                if total_cell_bytes + len(cell) > raw_len:
                    raise ValueError("decoded Mode 5 cell bytes exceed raw_len")

            if not terminated:
                raise ValueError("unterminated Mode 5 cell")
            if surround_target is not None:
                pred_b, lcp, lcs = surround_target
                suf = pred_b[len(pred_b) - lcs :] if lcs > 0 else b""
                val = pred_b[:lcp] + bytes(cell) + suf
            else:
                val = bytes(cell)
            if total_cell_bytes + len(val) > raw_len:
                raise ValueError("decoded Mode 5 cell exceeds raw_len")
            total_cell_bytes += len(val)
            col_arena.extend(val)
            grid[r][c] = val

            if val and val not in col_hist_set and len(col_hist) < 255:
                col_hist_set.add(val)
                col_hist.append(val)
            if c == idx_lhs:
                prev_r = seen_row_for_cell.get(val, -1)
                if prev_r >= 0:
                    matched_row_by_r[r] = prev_r
                seen_row_for_cell[val] = r

        if idx >= n_stream or col_stream[idx] != 0x02:
            raise ValueError("missing column terminator in Mode 5 stream")
        idx += 1
        decoded_cols.append(c)

    if idx != n_stream:
        raise ValueError("unconsumed trailing bytes in Mode 5 stream")
    if cp_idx != len(copy_params):
        raise ValueError("unconsumed copy_params in Mode 5 stream")

    out = bytearray()
    for r in range(n_rows):
        out.extend(seps[0])
        for c in range(n_cols - 1):
            out.extend(grid[r][c])
            out.extend(seps[c + 1])
        out.extend(grid[r][n_cols - 1])
        if r == n_rows - 1 and last_sep_override is not None:
            out.extend(last_sep_override)
        else:
            out.extend(seps[n_cols])
        if len(out) > raw_len:
            raise ValueError("reconstructed Mode 5 output exceeds raw_len")
    return bytes(out), offset


# ------------------------------------------------------ Public MARC v1 codecs


def compress_marc(
    raw: bytes,
    mode: int = MODE_STRUCT_REWRITE_PPMC,
    order: int = 3,
    allow_passthrough: bool = True,
) -> tuple[bytes, dict]:
    """Compress raw bytes into a self-contained MARC v1 archive."""
    t0 = time.perf_counter()
    raw_len = len(raw)
    if raw_len > MAX_U32:
        raise ValueError(f"raw input length {raw_len} exceeds MARC v1 uint32 limit")
    if not (0 <= order <= MAX_ORDER):
        raise ValueError(f"MARC context order {order} outside [0, {MAX_ORDER}]")

    if mode == MODE_STATIC_BYTE_O0:
        if raw_len > MAX_STATIC_O0_RAW_LEN:
            raise ValueError(
                f"MODE_STATIC_BYTE_O0 raw_len {raw_len} exceeds {MAX_STATIC_O0_RAW_LEN}"
            )
        counts = [1] * 256
        for b in raw:
            counts[b] += 1
        cum = _cum_from_counts(counts)
        total = cum[-1]
        enc = IntArithEncoder()
        ideal_bits = 0.0
        for b in raw:
            enc.encode_symbol(cum[b], cum[b + 1], total)
            ideal_bits += -math.log2(counts[b] / total)
        payload = enc.finish()
        hdr = struct.pack("<4sBI", MAGIC, MODE_STATIC_BYTE_O0, raw_len)
        pred = struct.pack("<256I", *counts)
        archive = hdr + pred + payload
        meta = {
            "mode": "marc_static_byte_o0",
            "header_bytes": len(hdr),
            "dictionary_bytes": 0,
            "schema_bytes": 0,
            "predictor_bytes": len(pred),
            "payload_bytes": len(payload),
            "total_archive_bytes": len(archive),
            "n_tokens": raw_len,
            "vocab": 256,
            "theoretical_bits": round(ideal_bits, 2),
        }
    elif mode == MODE_MATH_ATOM_LAPLACE:
        tok = BijectiveMathTokenizer.mine(raw)
        tokens = tok.encode(raw)
        vocab = tok.vocab_size
        tables: dict[tuple[int, ...], list[int]] = {}
        ctx: list[int] = []
        enc = IntArithEncoder()
        ideal_bits = 0.0
        for s in tokens:
            key = tuple(ctx[-order:]) if order > 0 else ()
            cnts = tables.get(key)
            if cnts is None:
                cnts = [1] * vocab
                tables[key] = cnts
            cum = _cum_from_counts(cnts)
            tot = cum[-1]
            enc.encode_symbol(cum[s], cum[s + 1], tot)
            ideal_bits += -math.log2(cnts[s] / tot)
            cnts[s] += 1
            if tot + 1 >= MAX_TOTAL_FREQ:
                for i in range(vocab):
                    cnts[i] = max(1, cnts[i] >> 1)
            if order > 0:
                ctx.append(s)
        payload = enc.finish()
        dict_bytes = tok.serialize_dict()
        hdr = struct.pack(
            "<4sBIBI", MAGIC, MODE_MATH_ATOM_LAPLACE, raw_len, order, len(tokens)
        )
        archive = hdr + dict_bytes + payload
        meta = {
            "mode": f"marc_atom_laplace_o{order}",
            "header_bytes": len(hdr),
            "dictionary_bytes": len(dict_bytes),
            "schema_bytes": 0,
            "predictor_bytes": 0,
            "payload_bytes": len(payload),
            "total_archive_bytes": len(archive),
            "n_tokens": len(tokens),
            "vocab": vocab,
            "theoretical_bits": round(ideal_bits, 2),
        }
    elif mode == MODE_MATH_ATOM_PPMC:
        tok = BijectiveMathTokenizer.mine(raw)
        tokens = tok.encode(raw)
        payload, ideal_bits = _encode_ppmc_tokens(tokens, tok.vocab_size, order)
        dict_bytes = tok.serialize_dict()
        hdr = struct.pack(
            "<4sBIBI", MAGIC, MODE_MATH_ATOM_PPMC, raw_len, order, len(tokens)
        )
        archive = hdr + dict_bytes + payload
        meta = {
            "mode": f"marc_atom_ppmc_o{order}",
            "header_bytes": len(hdr),
            "dictionary_bytes": len(dict_bytes),
            "schema_bytes": 0,
            "predictor_bytes": 0,
            "payload_bytes": len(payload),
            "total_archive_bytes": len(archive),
            "n_tokens": len(tokens),
            "vocab": tok.vocab_size,
            "theoretical_bits": round(ideal_bits, 2),
        }
    elif mode == MODE_STRUCT_REWRITE_PPMC:
        packed = _try_pack_structured_jsonl(raw)
        if packed is None:
            return compress_marc(
                raw,
                mode=MODE_MATH_ATOM_PPMC,
                order=order,
                allow_passthrough=allow_passthrough,
            )
        schema_bytes, col_stream = packed
        tok = BijectiveMathTokenizer.mine(col_stream)
        tokens = tok.encode(col_stream)
        payload, ideal_bits = _encode_ppmc_tokens(tokens, tok.vocab_size, order)
        dict_bytes = tok.serialize_dict()
        hdr = struct.pack(
            "<4sBIBI", MAGIC, MODE_STRUCT_REWRITE_PPMC, raw_len, order, len(tokens)
        )
        archive = hdr + schema_bytes + dict_bytes + payload
        meta = {
            "mode": f"marc_struct_ppmc_o{order}",
            "header_bytes": len(hdr),
            "dictionary_bytes": len(dict_bytes),
            "schema_bytes": len(schema_bytes),
            "predictor_bytes": 0,
            "payload_bytes": len(payload),
            "total_archive_bytes": len(archive),
            "n_tokens": len(tokens),
            "vocab": tok.vocab_size,
            "theoretical_bits": round(ideal_bits, 2),
        }
    elif mode == MODE_SYNTAX_REWRITE_PPMC:
        packed5 = _try_pack_syntax_jsonl(raw)
        if packed5 is None:
            return compress_marc(
                raw,
                mode=MODE_MATH_ATOM_PPMC,
                order=order,
                allow_passthrough=allow_passthrough,
            )
        schema_bytes, col_stream, syntax_stats = packed5
        tok = BijectiveMathTokenizer.mine(col_stream)
        tokens = tok.encode(col_stream)
        payload, ideal_bits = _encode_ppmc_tokens(tokens, tok.vocab_size, order)
        dict_bytes = tok.serialize_dict()
        hdr = struct.pack(
            "<4sBIBI", MAGIC, MODE_SYNTAX_REWRITE_PPMC, raw_len, order, len(tokens)
        )
        archive = hdr + schema_bytes + dict_bytes + payload
        meta = {
            "mode": f"marc_syntax_ppmc_o{order}",
            "header_bytes": len(hdr),
            "dictionary_bytes": len(dict_bytes),
            "schema_bytes": len(schema_bytes),
            "predictor_bytes": 0,
            "payload_bytes": len(payload),
            "total_archive_bytes": len(archive),
            "n_tokens": len(tokens),
            "vocab": tok.vocab_size,
            "theoretical_bits": round(ideal_bits, 2),
            "syntax_stats": syntax_stats,
        }
    else:
        raise ValueError(f"unknown MARC mode {mode}")

    if allow_passthrough and len(archive) >= raw_len + 9:
        hdr = struct.pack("<4sBI", MAGIC, MODE_RAW_PASSTHROUGH, raw_len)
        unguarded_bytes = len(archive)
        archive = hdr + raw
        meta = {
            "mode": meta["mode"] + "+passthrough_guard",
            "unguarded_archive_bytes": unguarded_bytes,
            "header_bytes": len(hdr),
            "dictionary_bytes": 0,
            "schema_bytes": 0,
            "predictor_bytes": 0,
            "payload_bytes": raw_len,
            "total_archive_bytes": len(archive),
            "n_tokens": raw_len,
            "vocab": 256,
            "theoretical_bits": float(raw_len * 8),
        }

    meta["raw_bytes"] = raw_len
    meta["bpb_payload"] = round((meta["payload_bytes"] * 8) / max(raw_len, 1), 4)
    meta["bpb_total"] = round((meta["total_archive_bytes"] * 8) / max(raw_len, 1), 4)
    meta["bpb_theoretical"] = round(meta["theoretical_bits"] / max(raw_len, 1), 4)
    meta["coder_overhead_bits"] = round(
        meta["payload_bytes"] * 8 - meta["theoretical_bits"], 2
    )
    meta["ratio_vs_raw"] = round(raw_len / max(meta["total_archive_bytes"], 1), 4)
    meta["encode_s"] = round(time.perf_counter() - t0, 4)
    return archive, meta


def decompress_marc(
    archive: bytes,
    max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
) -> bytes:
    """Decompress a MARC v1 archive back to exact raw bytes."""
    if max_output_bytes < 0:
        raise ValueError("max_output_bytes must be non-negative")
    if len(archive) < 9:
        raise ValueError("truncated MARC header")
    magic, mode, raw_len = struct.unpack_from("<4sBI", archive, 0)
    if magic != MAGIC:
        raise ValueError(f"bad MARC magic {magic!r}")
    if raw_len > max_output_bytes:
        raise ValueError(
            f"MARC raw_len {raw_len} exceeds max_output_bytes {max_output_bytes}"
        )
    offset = 9

    if mode == MODE_RAW_PASSTHROUGH:
        if len(archive) != offset + raw_len:
            raise ValueError(
                f"invalid MARC passthrough archive length {len(archive)} != {offset + raw_len}"
            )
        return archive[offset : offset + raw_len]

    if mode == MODE_STATIC_BYTE_O0:
        if raw_len > MAX_STATIC_O0_RAW_LEN:
            raise ValueError(
                f"MODE_STATIC_BYTE_O0 raw_len {raw_len} exceeds {MAX_STATIC_O0_RAW_LEN}"
            )
        if len(archive) < offset + 256 * 4 + 1:
            raise ValueError("truncated MARC static-byte header or payload")
        counts = list(struct.unpack_from("<256I", archive, offset))
        offset += 256 * 4
        for c in counts:
            if c == 0 or c >= QUARTER:
                raise ValueError(f"invalid static byte count {c}")
        cum = _cum_from_counts(counts)
        if cum[-1] >= QUARTER:
            raise ValueError(f"static total frequency {cum[-1]} >= {QUARTER}")
        dec = IntArithDecoder(archive[offset:])
        out = bytes(dec.decode_symbol(cum) for _ in range(raw_len))
        return out

    if mode == MODE_MATH_ATOM_LAPLACE:
        if len(archive) < offset + 5:
            raise ValueError("truncated MARC atom-laplace header")
        order, n_tokens = struct.unpack_from("<BI", archive, offset)
        offset += 5
        if order > MAX_ORDER:
            raise ValueError(f"MARC context order {order} exceeds {MAX_ORDER}")
        if n_tokens > raw_len or (raw_len == 0) != (n_tokens == 0):
            raise ValueError(
                f"invalid token count {n_tokens} for raw_len {raw_len}"
            )
        tok, offset = BijectiveMathTokenizer.deserialize_dict(archive, offset)
        if offset >= len(archive):
            raise ValueError("missing arithmetic payload in MARC atom-laplace")
        vocab = tok.vocab_size
        dec = IntArithDecoder(archive[offset:])
        tables: dict[tuple[int, ...], list[int]] = {}
        ctx: list[int] = []
        tokens: list[int] = []
        for _ in range(n_tokens):
            key = tuple(ctx[-order:]) if order > 0 else ()
            cnts = tables.get(key)
            if cnts is None:
                cnts = [1] * vocab
                tables[key] = cnts
            cum = _cum_from_counts(cnts)
            tot = cum[-1]
            s = dec.decode_symbol(cum)
            tokens.append(s)
            cnts[s] += 1
            if tot + 1 >= MAX_TOTAL_FREQ:
                for i in range(vocab):
                    cnts[i] = max(1, cnts[i] >> 1)
            if order > 0:
                ctx.append(s)
        out = tok.decode(tokens, max_output_bytes=raw_len)
        if len(out) != raw_len:
            raise ValueError(f"decoded length {len(out)} != {raw_len}")
        return out

    if mode == MODE_MATH_ATOM_PPMC:
        if len(archive) < offset + 5:
            raise ValueError("truncated MARC atom-ppmc header")
        order, n_tokens = struct.unpack_from("<BI", archive, offset)
        offset += 5
        if order > MAX_ORDER:
            raise ValueError(f"MARC context order {order} exceeds {MAX_ORDER}")
        if n_tokens > raw_len or (raw_len == 0) != (n_tokens == 0):
            raise ValueError(
                f"invalid token count {n_tokens} for raw_len {raw_len}"
            )
        tok, offset = BijectiveMathTokenizer.deserialize_dict(archive, offset)
        if offset >= len(archive):
            raise ValueError("missing arithmetic payload in MARC atom-ppmc")
        tokens = _decode_ppmc_tokens(archive[offset:], n_tokens, tok.vocab_size, order)
        out = tok.decode(tokens, max_output_bytes=raw_len)
        if len(out) != raw_len:
            raise ValueError(f"decoded length {len(out)} != {raw_len}")
        return out

    if mode == MODE_STRUCT_REWRITE_PPMC:
        if len(archive) < offset + 5:
            raise ValueError("truncated MARC struct-ppmc header")
        order, n_tokens = struct.unpack_from("<BI", archive, offset)
        offset += 5
        if order > MAX_ORDER:
            raise ValueError(f"MARC context order {order} exceeds {MAX_ORDER}")
        if raw_len == 0:
            raise ValueError("MODE_STRUCT_REWRITE_PPMC invalid for empty input")
        n_rows, n_cols, _, _, _, s_off = _parse_schema_header(archive, offset, raw_len)
        max_col_bytes = 2 * raw_len + n_rows * n_cols + n_cols + 64
        if n_tokens == 0 or n_tokens > max_col_bytes:
            raise ValueError(
                f"invalid structured token count {n_tokens} (max {max_col_bytes})"
            )
        tok, p_off = BijectiveMathTokenizer.deserialize_dict(archive, s_off)
        if p_off >= len(archive):
            raise ValueError("missing arithmetic payload in MARC struct-ppmc")
        tokens = _decode_ppmc_tokens(archive[p_off:], n_tokens, tok.vocab_size, order)
        col_stream = tok.decode(tokens, max_output_bytes=max_col_bytes)
        out, _ = _unpack_structured_jsonl(archive, offset, col_stream, raw_len)
        if len(out) != raw_len:
            raise ValueError(f"decoded length {len(out)} != {raw_len}")
        return out

    if mode == MODE_SYNTAX_REWRITE_PPMC:
        if len(archive) < offset + 5:
            raise ValueError("truncated MARC syntax-ppmc header")
        order, n_tokens = struct.unpack_from("<BI", archive, offset)
        offset += 5
        if order > MAX_ORDER:
            raise ValueError(f"MARC context order {order} exceeds {MAX_ORDER}")
        if raw_len == 0:
            raise ValueError("MODE_SYNTAX_REWRITE_PPMC invalid for empty input")
        n_rows, n_cols, _, _, _, s_off = _parse_schema_header(
            archive, offset, raw_len, allow_odd_cp=True
        )
        max_col_bytes = 2 * raw_len + n_rows * n_cols + n_cols + 64
        if n_tokens == 0 or n_tokens > max_col_bytes:
            raise ValueError(
                f"invalid syntax token count {n_tokens} (max {max_col_bytes})"
            )
        tok, p_off = BijectiveMathTokenizer.deserialize_dict(archive, s_off)
        if p_off >= len(archive):
            raise ValueError("missing arithmetic payload in MARC syntax-ppmc")
        tokens = _decode_ppmc_tokens(archive[p_off:], n_tokens, tok.vocab_size, order)
        col_stream = tok.decode(tokens, max_output_bytes=max_col_bytes)
        out, _ = _unpack_syntax_jsonl(archive, offset, col_stream, raw_len)
        if len(out) != raw_len:
            raise ValueError(f"decoded length {len(out)} != {raw_len}")
        return out

    raise ValueError(f"unknown MARC mode {mode}")


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()
