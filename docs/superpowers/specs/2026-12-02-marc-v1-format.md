# MARC v1 Lossless Mathematical Archive Format Specification

**Date:** 2026-12-02  
**Status:** Canonical wire specification (MARC v1, Modes `0..4`)  
**Implementations:**
- Reference Python implementation: `llmopt/archive.py` (`39hops/llmopt`)
- Standalone STL-only C++23 implementation: `include/ax/core/marc.hpp`, `src/core/marc.cpp`, `tools/marc_main.cpp` (`39hops/axiom`)

---

## 1. Scope & Determinism Guarantees

MARC v1 (**M**athematical **AR**chive **C**odec) is a self-contained, zero-floating-point lossless byte archive format specialized for mathematical derivation chains, symbolic proof certificates, power series, and structured JSONL research corpora.

- **Exact byte bijection:** For any finite byte sequence `raw` of length $0 \le N \le N_{\max}(\text{mode})$, `decompress_marc(compress_marc(raw)) == raw` bit-for-bit, preserving whitespace, newline conventions (`\n`, `\r\n`, `\r`), UTF-8/arbitrary binary bytes `0x00..0xFF`, and JSON key/formatting layout.
- **Zero floating-point entropy coding:** Both encoder and decoder use 32-bit unsigned state registers (`low`, `high`, `value`) with 64-bit unsigned intermediate products (`uint64_t`). Encoded bitstreams are independent of FPU rounding mode, hardware platform, and math library implementation.
- **Cross-language encoded equality:** Given identical `(raw, mode, order, allow_passthrough)` arguments, compliant Python and C++23 encoders emit byte-for-byte identical archives (`SHA-256(archive_py) == SHA-256(archive_cpp)`).

---

## 2. Outer Wire Header & Endianness

All multi-byte integer fields in MARC v1 are **unsigned little-endian** (`<` in Python `struct`):
- `u8`: 1-byte unsigned integer (`0..255`)
- `u16`: 2-byte little-endian unsigned integer (`0..65,535`)
- `u32`: 4-byte little-endian unsigned integer (`0..4,294,967,295`)

Every MARC v1 archive begins with a mandatory **9-byte outer header**:

| Byte Offset | Type | Field | Constraints / Meaning |
| --- | --- | --- | --- |
| `0..3` | `char[4]` | `magic` | Exact ASCII bytes `"MARC"` (`0x4D 0x41 0x52 0x43`) |
| `4` | `u8` | `mode` | `0..4` in MARC v1 (`>4` reserved for future versioned extensions) |
| `5..8` | `u32` | `raw_len` | Exact uncompressed byte length $N$ |

### Input Size & Resource Limits

1. **Wire format upper bound:** `raw_len` is `u32`, capping a single MARC v1 frame at $2^{32} - 1 = 4,294,967,295\text{ B}$ (`4 GiB - 1`).
   - **Mode 1 (`STATIC_BYTE_O0`) stricter arithmetic bound:** Mode 1 initializes 256 byte counts to `1` and adds raw byte occurrences without rescaling, so $\text{total} = 256 + N$. Because the 32-bit coder requires $\text{total} < 2^{30}$ (`QUARTER = 1,073,741,824`), Mode 1 requires $N \le 2^{30} - 257 = 1,073,741,567\text{ B}$ (`~1.0 GiB`). Encoders MUST reject or rescale above this bound; decoders MUST verify $\sum_{b=0}^{255} c_b < 2^{30}$ and $c_b > 0$ for every $b$.
2. **Decoder resource cap (`max_output_bytes`):** Single-buffer decoders MUST enforce a configurable `max_output_bytes` limit (default `268,435,456` = `256 MiB`) BEFORE allocating output or token buffers, rejecting any archive whose `raw_len > max_output_bytes`.
3. **Token-count amplification guards:**
   - In Modes `2` and `3`, every token in `BijectiveMathTokenizer` expands to $\ge 1$ raw byte (`0..255` = 1 byte, `256..vocab-1` = $2..64$ bytes). Therefore `n_tokens > raw_len` is **impossible** for any valid archive; decoders MUST reject `n_tokens > raw_len` immediately (preventing small malformed headers from triggering $2^{32}$-iteration decode loops). Also when `raw_len > 0` and `n_tokens == 0`, decoders MUST reject.
   - In Mode `4`, `col_stream` adds `1` cell terminator (`0x01`) per cell, `1` column terminator (`0x02`) per column, and at most `1` escape prefix byte per raw byte (`0x00`), while omitting JSON separator templates; thus `len(col_stream) <= 2 * raw_len + n_rows * n_cols + n_cols + 64` and `n_tokens <= len(col_stream)` bounded by `max_tokens = 2 * max_output_bytes + 65,536`.

---

## 3. Mode-Specific Binary Layouts

### Mode `0`: `MODE_RAW_PASSTHROUGH`
Used automatically when `allow_passthrough=True` and `len(candidate_archive) >= raw_len + 9`, bounding worst-case expansion on incompressible data to **strictly `+9` bytes** (including `b"" -> 9 B`).

| Offset | Type | Field | Validation |
| --- | --- | --- | --- |
| `0..8` | `Header` | `magic="MARC", mode=0, raw_len` | `raw_len <= max_output_bytes` |
| `9..9+raw_len-1` | `u8[raw_len]` | `raw` | Exact archive length MUST equal `9 + raw_len` |

### Mode `1`: `MODE_STATIC_BYTE_O0`
Static order-0 Laplace-smoothed byte table + arithmetic bitstream.

| Offset | Type | Field | Validation |
| --- | --- | --- | --- |
| `0..8` | `Header` | `magic="MARC", mode=1, raw_len` | `raw_len <= min(max_output_bytes, 2^30 - 257)` |
| `9..1032` | `u32[256]` | `counts[0..255]` | Every `counts[b] >= 1`; $\sum counts[b] < 2^{30}$ (`QUARTER`) |
| `1033..end` | `u8[...]` | `payload` | Non-empty arithmetic bitstream (`>= 1` byte) |

### Mode `2`: `MODE_MATH_ATOM_LAPLACE`
Self-describing mined atom dictionary + adaptive prequential Laplace order-`order` table.

| Offset | Type | Field | Validation |
| --- | --- | --- | --- |
| `0..8` | `Header` | `magic="MARC", mode=2, raw_len` | `raw_len <= max_output_bytes` |
| `9` | `u8` | `order` | `0 <= order <= 8` |
| `10..13` | `u32` | `n_tokens` | `n_tokens <= raw_len`; `(raw_len == 0) == (n_tokens == 0)` |
| `14..d_end-1` | `AtomDict` | `dict` | See §5 (`n_atoms <= 512`, atom len `2..64`, unique) |
| `d_end..end` | `u8[...]` | `payload` | Non-empty arithmetic bitstream (`>= 1` byte) |

Adaptive table semantics: for each context tuple `ctx[-order:]`, initialize `cnts = [1] * vocab`. After coding symbol `s` with cumulative counts `cum` (`tot = cum[vocab]`), increment `cnts[s] += 1`; if `tot + 1 >= MAX_TOTAL_FREQ` (`1,048,576`), rescale `cnts[i] = max(1, cnts[i] >> 1)` for `i = 0..vocab-1`.

### Mode `3`: `MODE_MATH_ATOM_PPMC`
Self-describing mined atom dictionary + exact-integer PPM-C with exclusion.

| Offset | Type | Field | Validation |
| --- | --- | --- | --- |
| `0..8` | `Header` | `magic="MARC", mode=3, raw_len` | `raw_len <= max_output_bytes` |
| `9` | `u8` | `order` | `0 <= order <= 8` |
| `10..13` | `u32` | `n_tokens` | `n_tokens <= raw_len`; `(raw_len == 0) == (n_tokens == 0)` |
| `14..d_end-1` | `AtomDict` | `dict` | See §5 (`n_atoms <= 512`, atom len `2..64`, unique) |
| `d_end..end` | `u8[...]` | `payload` | Non-empty arithmetic bitstream (`>= 1` byte) |

### Mode `4`: `MODE_STRUCT_REWRITE_PPMC`
Uniform-schema JSONL separator extraction + column-major intra-row / chain-transition reference coding + mined atom dictionary + PPM-C. Falls back to Mode `3` when input is not uniform-template JSONL with `>= 4` rows and `1..64` columns.

| Offset | Type | Field | Validation |
| --- | --- | --- | --- |
| `0..8` | `Header` | `magic="MARC", mode=4, raw_len` | `raw_len <= max_output_bytes` |
| `9` | `u8` | `order` | `0 <= order <= 8` |
| `10..13` | `u32` | `n_tokens` | `n_tokens <= 2 * raw_len + 65536` |
| `14..s_end-1` | `Schema` | `schema_bytes` | See §7 |
| `s_end..d_end-1` | `AtomDict` | `dict` | See §5 |
| `d_end..end` | `u8[...]` | `payload` | Non-empty arithmetic bitstream (`>= 1` byte) |

---

## 4. 32-Bit Integer Arithmetic Coder (`IntArithEncoder` / `IntArithDecoder`)

### Constants
- `PRECISION = 32`
- `FULL = 1ULL << 32` (`0x1_0000_0000`)
- `HALF = 1ULL << 31` (`0x8000_0000`)
- `QUARTER = 1ULL << 30` (`0x4000_0000`)
- `THREE_QUARTER = HALF + QUARTER` (`0xC000_0000`)
- `MASK = FULL - 1` (`0xFFFF_FFFF`)
- `MAX_TOTAL_FREQ = 1 << 20` (`1,048,576`)

### Overflow & Underflow Invariants
- At entry to every symbol step, `0 <= low < high <= MASK`, with `high - low >= QUARTER` (because renormalization exits only when `low < QUARTER && high >= HALF` or `low < HALF && high >= THREE_QUARTER`, both guaranteeing `high - low >= QUARTER = 2^30`).
- Since `0 < total < QUARTER = 2^30` and `rng = uint64_t(high) - uint64_t(low) + 1 > QUARTER >= total + 1`, every positive symbol count `cum_hi - cum_lo >= 1` yields:
  $$\left\lfloor \frac{\text{rng} \cdot \text{cum\_hi}}{\text{total}} \right\rfloor - \left\lfloor \frac{\text{rng} \cdot \text{cum\_lo}}{\text{total}} \right\rfloor \ge \left\lfloor \frac{\text{rng}}{\text{total}} \right\rfloor \ge 1,$$
  so `new_low <= new_high` holds strictly without interval collapse.
- Intermediate products `rng * cum_hi` and `(value - low + 1) * total` are bounded by $2^{32} \cdot 2^{30} = 2^{62} < 2^{64} - 1$, fitting cleanly in `uint64_t` with 2 bits of headroom.

### Termination & Padding
- `BitWriter` packs bits MSB-first per byte; `finish()` left-shifts any partial final byte (`_cur << (8 - _nbits)`).
- `IntArithEncoder::finish()` increments `pending += 1` and calls `_emit(low < QUARTER ? 0 : 1)`, outputting at least 2 disambiguating bits so the decoder's 32-bit lookahead `value` (padded with `0` bits past EOF) lands strictly inside the final interval.

---

## 5. Bijective Mathematical Atom Dictionary (`AtomDict`)

### Binary Serialization
- `u16 n_atoms` (`0 <= n_atoms <= 512`; encoder default `max_atoms = 96`)
- Repeated `n_atoms` times:
  - `u8 atom_len` (`2 <= atom_len <= 64`)
  - `u8[atom_len] atom_bytes` (must be pairwise distinct)

### Deterministic Mining (`BijectiveMathTokenizer::mine`)
1. Left-to-right non-overlapping regex scan over `stream` matching the alternation:
   - `[A-Za-z_][A-Za-z0-9_]*\(`
   - `\*\*[0-9]+`
   - `\^[0-9]+`
   - ` := by [A-Za-z_]+`
   - `"[A-Za-z_][A-Za-z0-9_-]*": ?`
   - `"[A-Za-z_][A-Za-z0-9_-]*"`
   - `\x00[\x80-\x8f]|\x00[\x10-\x1f]`
   - `\r\n|, |\)\*| \+ | - | = `
2. Count every matched span `tok` with `2 <= len(tok) <= 64`.
3. Compute `savings = freq * (len(tok) - 1) - (len(tok) + 3) * 2`. Retain candidates with `freq >= 4` and `savings > 16`.
4. Sort retained candidates by `(-savings, tok)` (lexicographical unsigned byte order tie-break) and keep the first `max_atoms` (`96`).
5. Assign token IDs `0..255` to single bytes and `256..256 + len(atoms) - 1` to `atoms` in sorted order. Within each first-byte bucket `b`, sort atoms **stably** by descending byte length (`-len(atom)`), then greedy-match left-to-right.

---

## 6. PPM-C with Exclusion (`_encode_ppmc_tokens` / `_decode_ppmc_tokens`)

For each token `s` in `tokens` (with `max_k = min(max_order, len(ctx))`, default `max_order = 3`):
1. Initialize `excluded = empty`, `visited = []`.
2. For `k = max_k` down to `0`:
   - `key = ctx[len(ctx) - k .. len(ctx) - 1]` (`()` for `k == 0`); append `key` to `visited`.
   - Look up `node = nodes[key]`. If absent or empty, continue.
   - Collect `active_syms` in **strictly ascending symbol-ID order** (`sym` not in `excluded`). If `active_syms` is empty, continue.
   - Let `act_sum = sum(active_cnts)`, `esc = len(active_syms)` (Method C escape weight), `total = act_sum + esc`.
   - If `s` is at `active_syms[idx]` with cumulative prefix `cum`, code `[cum, cum + cnt) / total` and stop descending (`encoded = true`).
   - Otherwise code escape `[act_sum, total) / total`, add all `active_syms` to `excluded`, and continue to `k - 1`.
3. If `s` escaped order `0` (order `-1`): let `rem_count = vocab - len(excluded)` (`>= 1`) and `rank = |{u in 0..s-1 : u not in excluded}|`; code `[rank, rank + 1) / rem_count`.
4. Update counts (`bump(s)`) along **every context in `visited`** (from `max_k` down to the matched order, or down to `0` on order `-1` escape):
   - `counts[s] += 1; total += 1;`
   - If `total + len(counts) >= MAX_TOTAL_FREQ` (`1,048,576`): replace every `v` in `counts` with `max(1, v >> 1)` and recompute `total`.

---

## 7. Mode `4` Structured JSONL & Rewrite-Conservation Transform

### Row Template Conditions
1. Split `raw` into lines keeping line endings (`\r\n`, `\n`, or `\r`). Require `n_rows >= 4`.
2. Parse each line as flat top-level JSON object spans `(seps[0..C], vals[0..C-1])` where `1 <= C <= 64` and `seps[0] + vals[0] + seps[1] + ... + vals[C-1] + seps[C] == line` byte-for-byte.
3. Require identical `C` and `seps[0..C-1]` across all rows, identical `seps[C]` across rows `0..n_rows - 2`, and optional `last_sep_override` on row `n_rows - 1` (handling missing/different EOF newline). Every separator length must fit in `u16` (`<= 65,535`).

### Schema Wire Layout (`Schema`)
- `u32 n_rows` (`>= 4`)
- `u8 n_cols` (`1..64`)
- Repeated `n_cols + 1` times: `u16 slen`, `u8[slen] sep_bytes`
- `u8 has_override` (`0` or `1`); if `1`: `u16 olen`, `u8[olen] last_sep_override` (decoders MUST reject `has_override not in {0, 1}`)
- `u32 cp_len` (MUST be even: `cp_len % 2 == 0`), followed by `u8[cp_len] copy_params`

### Column-Major Reference & Escape Stream (`col_stream`)
Iterate `c = 0..n_cols - 1`, and inside each column `r = 0..n_rows - 1`:
1. Build deterministic reference list `refs` (max `15` unique non-empty byte strings, preserving first-insertion order):
   - If `r + 1 < n_rows`: `grid[r + 1][prev_c]` for `prev_c = 0..c - 1` (catches chain step `nxt[r] == cur[r + 1]`, since column `prev_c < c` is already decoded for all rows!).
   - `grid[r][prev_c]` for `prev_c = c - 1` down to `0` (catches intra-row rewrite `cur[r] -> nxt[r]`, `lhs -> rhs -> lean`).
   - If `r > 0`: `grid[r - 1][c]` (catches repeated column values across adjacent rows).
2. Encode `val = grid[r][c]`:
   - **Full-cell match:** if `len(val) >= 2` and `val == refs[k]`, emit `0x00, 0x80 | k` and finish cell.
   - **Subtree copy (`>= 24` B):** if `len(val) >= 24`, index first-seen 12-byte anchors `ref[off : off + 12] -> (k, off)` for `k = 0..len(refs) - 1` and `0 <= off <= min(len(ref), 255) - 24`. Scan `i = 0..len(val) - 1`: if `i + 24 <= len(val)` and `val[i : i + 12]` hits `(k, off)` extending to `ln >= 24` (`ln <= min(255, len(val) - i, len(refs[k]) - off)`), emit `0x00, 0x10 | k` to `col_stream` and append `u8(off), u8(ln)` to `copy_params`, advancing `i += ln`.
   - **Literal / escaped control byte:** bytes `0x00, 0x01, 0x02` emit `0x00, b`; bytes `0x03..0xFF` emit `b`.
3. Append cell terminator `0x01` after each `(r, c)`; append column terminator `0x02` after finishing all rows of column `c`.
4. **Strict decoder verification:** Decoders MUST reject any stream where:
   - `0x00` appears at end-of-cell/stream without a tag byte;
   - `tag` is outside `{0x00, 0x01, 0x02, 0x10..0x1F, 0x80..0x8F}`;
   - `(tag & 0x0F) >= len(refs)`;
   - `0x10..0x1F` exceeds `copy_params` (`cp_idx + 2 > cp_len`), has `ln == 0`, or `off + ln > len(refs[tag & 0x0F])`;
   - any cell lacks its `0x01` terminator, any column lacks its `0x02` terminator, or unconsumed trailing bytes remain in `col_stream` (`idx != len(col_stream)`) or `copy_params` (`cp_idx != cp_len`);
   - reconstructed output exceeds `max_output_bytes` or differs from `raw_len`.


---

## 8. Mode `5` (`MODE_SYNTAX_REWRITE_PPMC`) — Cross-Grammar Homomorphism & Long-Distance Subtrees

Mode `5` uses the outer header `"MARC" + u8(5) + u32_le(raw_len) + u8(order) + u32_le(n_tokens) + Schema + Dict + Payload` (with `allow_odd_cp = true`, `cp_len <= 3 * raw_len`), adding three lossless structural primitives:

1. **Dependency-ordered columns:** When a `"lean"` column is present, it is encoded/decoded last (`syntax_col_order`) after `"lhs"`, `"rhs"`, `"tactic"`, and `"atoms"` are decoded.
2. **Cross-grammar homomorphism predictor (`predict_lean_json_cells`):** Deterministically projects `(lhs, rhs, tactic, atoms)` into `(raw_stmt, canon_stmt)` and prepends both to `refs` (`0x00, 0x80` / `0x81` = `0`-byte exact match; `0x00, 0x04` / `0x05` + `u8(lcp), u8(lcs)` = surround patch).
3. **Multi-row & long-distance columnar history:**
   - `0x00, 0x03` + `u8(h_idx)`: copies exact cell `col_hist[h_idx]` (`0 <= h_idx < 255`) seen earlier in column `c`.
   - `0x00, 0x06` + `u16_le(back_dist) + u8(ln)`: copies `ln` bytes (`1 <= ln <= 255`, `ln <= back_dist <= committed_len`, `back_dist <= 65535`) from committed bytes of column `c` (`col_arena[committed_len - back_dist : committed_len - back_dist + ln]`).

---

## 9. `MARB` v1 Streaming Multi-Block Container (`kStreamMagic = "MARB"`)

Supports bounded-memory `std::istream -> std::ostream` streaming, `uint64_t` (`> 4 GiB`) inputs, independent $O(1)$ random-access block decoding, IEEE 802.3 `CRC-32` integrity verification, high-entropy fast bailout, and deterministic parallel block processing (`std::jthread`).

### Outer Stream Header (`24` bytes, little-endian)
| Offset | Type | Field | Description |
|---:|---|---|---|
| `0..4` | `char[4]` | `magic` | `"MARB"` (`0x4D 0x41 0x52 0x42`) |
| `4` | `u8` | `version` | `1` |
| `5` | `u8` | `mode` | Default block mode (`0..5`) |
| `6` | `u8` | `order` | Default PPM-C / Laplace order (`0..8`) |
| `7` | `u8` | `flags` | `0x01`: known total size; `0x02`: newline-aligned blocks; `0x04`: high-entropy bailout |
| `8..12` | `u32` | `block_bytes` | Maximum uncompressed bytes per block (`256 .. 67,108,864`; default `262,144`) |
| `12..16` | `u32` | `max_trie_nodes` | Per-block PPM-C trie node cap (`0` = unbounded; default `65,536`) |
| `16..24` | `u64` | `declared_raw_bytes` | Exact total raw bytes if `flags & 0x01`, else `0xFFFFFFFFFFFFFFFF` |

### Data Blocks & `16`-Byte EOF Footer
- **Data Block (`raw_block_len > 0`):** `u32 raw_block_len` (`1..block_bytes`) + `u32 comp_block_len` + `u32 raw_block_crc32` (IEEE 802.3 `0xEDB88320`) + `u8[comp_block_len]` self-contained inner `MARC` frame.
- **EOF Footer (`raw_block_len == 0`):** `u32(0)` + `u64 final_total_raw_bytes` + `u32 stream_crc32` (combined across all blocks via $\mathbb{F}_2$ operator squaring `crc32_combine`). Decoders MUST verify every block `CRC-32`, `final_total_raw_bytes`, `declared_raw_bytes` (when `flags & 0x01`), `stream_crc32`, and absence of trailing bytes.
