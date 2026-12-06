# MARC v1 Lossless Mathematical Archive Format Specification

**Date:** 2026-12-02 (updated 2026-12-03 for MARB v2.1)  
**Status:** Canonical wire specification (MARC v1/v2 Modes `0..5` & MARB v1/v2.1 streaming containers)  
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

---

## 10. `MARB` v2.1 Shared-Dictionary & Indexed Streaming Container (`version = 2`)

`MARB` v2.1 (`kStreamVersion = 2`) preserves 100% backward compatibility with `MARC` v1/v2 and `MARB` v1 while closing the cross-block dictionary, `copy_params`, and random-access gaps without introducing sequential inter-block entropy-coder dependencies.

### Outer Header (`24` bytes) & Optional Compressed Header Dictionary
- Uses the same 24-byte outer header layout as §9 with `version = 2` and extended `flags`:
  - `0x01`: `kStreamFlagKnownTotal` (`declared_raw_bytes` exact)
  - `0x02`: `kStreamFlagNewlineAlign` (newline-aligned block splits on `[0.75 * B, B]`)
  - `0x04`: `kStreamFlagHighEntropy` (`O(N)` incompressible block bailout)
  - `0x08`: `kStreamFlagWarmPpmc` (each block clones a frozen read-only `base_ppmc_arena` synthesized deterministically from the shared dictionary with `0` extra wire bytes)
  - `0x10`: `kStreamFlagHasHeaderDict` (12-byte header-dictionary prefix + compressed `"MSHD"` blob immediately follows byte `24`)
  - `(flags >> 5) & 0x07`: `DictMode` (`0 = kNone`, `1 = kAtomsOnly`, `2 = kPrefixHeaderDict`, `3 = kBlock0Seed`, `4 = kGlobalHeaderDict`)
- **Header Dictionary Blob (present iff `flags & 0x10`):**
  - `u32 dict_comp_len` + `u32 dict_raw_len` (`14 <= dict_raw_len <= 524,288`) + `u32 dict_raw_crc32` + `u8[dict_comp_len]` (`MARC` Mode 3 compressed `"MSHD"` payload). Decoders MUST verify `dict_raw_len <= 524,288` BEFORE allocation and check `crc32_ieee(raw_dict) == dict_raw_crc32`.
  - Uncompressed `"MSHD"` layout: `"MSHD"` (`4 B`) + `u8 dict_version` (`1`) + `u8 dflags` (`0x01` cells, `0x02` subtrees, `0x04` row templates; `dflags & ~0x07 == 0`) + `AtomDict` (`n_atoms <= 512`) + `u16 n_cells` (`<= 8,192`, each `u16 len <= 16,384` + bytes) + `u16 n_templates` (`<= 8,192`: `lhs` array, `rhs` array with `0xFFFF` sentinel when `rhs == lhs`, `atoms` array) + `u32 subtree_arena_len` (`<= 65,535`) + `u8[subtree_arena_len]`.
- **`Block0Seed` (`DictMode = 3`):** Emits `0` header dictionary bytes (`flags & 0x10 == 0`). Block `0` is encoded as a self-contained `"MARC"` frame; its decoded bytes deterministically seed `SharedDict` (including up to `64 KiB` of packed column stream for `base_ppmc_arena` warmup) for all blocks $k \ge 1$. Random-access readers decode Block `0` once on cold initialization and cache `SharedDict` for all subsequent $O(1)$ warm block reads.

### Shared-Dictionary Inner Block Frame (`"MRCS"`) & Compressed `copy_params`
- Blocks referencing a shared dictionary omit redundant per-block `AtomDict` bytes and use inner magic `"MRCS"` (`0x4D 0x52 0x43 0x53`):
  `char[4] "MRCS"` + `u8 inner_mode` (`2..5`) + `u32 raw_len` + `u8 order` + `u32 n_tokens` + `[Schema if mode in {4, 5}]` + `payload`.
- **Extended Mode 5 shared-dictionary tags (`col_stream`):**
  - `0x00, 0x07` + `u16_le(s_idx)`: copies exact frequent cross-block cell `shared.cells[s_idx]` (`s_idx < shared.cells.size()`).
  - `0x00, 0x08` + `u16_le(shared_off) + u8(ln)`: copies `ln` bytes (`38 <= ln <= 255`, `shared_off + ln <= shared.subtree_arena.size()`) from the immutable `shared.subtree_arena`.
  - Cross-block `RowTemplate`: when row `r`'s `lhs` matches `shared.templates[t].lhs` and has no earlier intra-block duplicate row, `(tp.rhs, tp.atoms)` is pushed into `refs` (`0x00, 0x80 | k` = `0` side-channel bytes).
- **Order-1 PPM-C `copy_params` compression:** In `"MRCS"` Mode `4`/`5` schemas, if bit `31` of `cp_hdr` is set (`cp_hdr & 0x80000000`), `cp_raw_len = cp_hdr & 0x7FFFFFFF` (`1 <= cp_raw_len <= 3 * raw_len + 64`) is followed by `u32 cp_comp_len` and `u8[cp_comp_len]` Order-1 byte PPM-C bitstream (`max_trie_nodes = 4,096`).

### Depth-1 Exact-Block Deduplication (`0x80000004`)
- Within a bounded write-once canonical window (`<= 16 MiB` total raw bytes, max `64` slots), if block `j` is byte-for-byte identical (`CRC-32` + full `memcmp`) to an earlier canonical non-reference block `i < j`, block `j` is emitted with `comp_block_len = 0x80000004` (`kCompFlagDedupRef | 4`) and a 4-byte payload `u32_le(i)`.
- **Depth-1 invariant:** Canonical targets MUST NOT themselves be dedup references (`!target.is_dedup`), bounding random-access lookup to at most 1 canonical block read (zero reference chains) and rejecting forward/self references (`i >= j`).

### Bounded Footer Block Index & `32`-Byte `"BMF2"` Trailer
- After the last data block, `MARB` v2.1 writes a 4-byte EOF block sentinel `u32_le(0)`.
- If `total_blocks <= max_index_entries` (default `262,144`), an array of `total_blocks` **32-byte `IndexRecord`s** follows immediately at `index_offset`:
  `u64 raw_offset` + `u64 archive_payload_offset` + `u32 raw_len` + `u32 comp_len_and_flag` + `u32 raw_crc32` + `u32 aux_info` (`ref_block_index` if dedup, else `inner_mode`). If `total_blocks > max_index_entries`, the encoder drops the in-RAM index (`index_offset = 0`, `index_crc32 = 0`) so streaming memory stays strictly $O(1)$ on unbounded multi-GiB pipes.
- Every `MARB` v2.1 stream ends with a **32-byte `"BMF2"` trailer**:
  `u64 final_total_raw_bytes` + `u32 stream_crc32` + `u32 total_blocks_u32` (`0xFFFFFFFF` if `> 2^32 - 1`) + `u64 index_offset` + `u32 index_crc32` + `char[4] "BMF2"`.
- `MarbRandomReader(std::istream&)` seeks to `EOF - 32`, validates `"BMF2"` and `index_crc32`, loads only the header, optional shared dictionary, and compact 32 B/block index, and serves `read_block(k)` / `read_raw_slice(offset, len)` via `seekg` without reading non-target blocks into RAM.

---

## 11. `MARB` v2.2 Content-Defined Chunking (`--cdc`, Zero Wire-Format Bump)

Fixed-offset block chunking suffers catastrophic boundary-shift desynchronization whenever an insertion, deletion, or unaligned prefix precedes a repeated segment (e.g., `multi_math_stream_10mb` had `0` dedup hits under fixed `256 KiB` chunks because its middle `zx_farm1` slice had length `2,499,768 B`, shifting all subsequent block boundaries by `+140,472 B`).

`MARB` v2.2 (`StreamOptions::content_defined_chunking = true`, CLI `--cdc`) adds shift-resilient **Normalized FastCDC** strictly inside the chunk-boundary producer while preserving **100% `MARB` v2 (`version = 2`) wire compatibility**:

1. **64-bit Gear Rolling Hash (`kGearTable`):** Compile-time deterministic `SplitMix64(0x4D41524243444331ULL + i)` 256-entry table with step `fp = (fp << 1) + kGearTable[byte]`, whose top bit depends on a local causal window of `<= 64` bytes (guaranteed re-synchronization within one block after an arbitrary byte insertion).
2. **Normalized Two-Mask Chunking (`[min_chunk, normal_chunk, max_chunk]`):**
   - Given target `B = opts.block_bytes` (`--block-kib`), sets `min_chunk = max(256, B / 4)`, `normal_chunk = B`, and `max_chunk = min(kMaxStreamBlockBytes, 2 * B)`.
   - Writes `hdr_block_bytes = max_chunk` in the 24-byte `MARB` header so unmodified `MARB` v2 decoders, `MarbRandomReader` binary-search `IndexRecord` offsets, and `max_dedup_slots_for_block` validate variable-sized CDC blocks (`raw_block_len <= max_chunk`) with zero format changes.
   - Uses strict mask (`bits + 1` top MSBs zero) on `[min_chunk, normal_chunk)` and relaxed mask (`max(1, bits - 1)` top MSBs zero) on `[normal_chunk, max_chunk)` to concentrate chunk lengths tightly around `B` and prevent pathologically tiny or max-capped tail runs.
3. **Shift-Invariant Local Forward Newline Snapping (`<= 2048 B`):** When `newline_align` is enabled, once the Gear hash fires at anchor `pos`, the splitter scans forward up to `min(max_chunk, pos + 2048)` for the first `'\n'` so Mode 4/5 JSONL blocks remain cleanly line-aligned while keeping the cut point 100% determined by local content around `pos` (never dependent on block-start offset).
4. **Determinism & Parallelism:** Because `read_next_chunk` cuts chunks sequentially on the input stream before dispatching independent `(block_index, raw_chunk)` jobs to the worker pool, archive bytes are **bit-for-bit identical** between `--threads 1` and `--threads 8`.

---

## 12. `MARB` v2.3 Sub-Block CDC Subtree Anchoring (Zero Wire-Format Bump)

In `MARB` v2.1–v2.2, `build_shared_dict_from_samples` mined `SharedDict::subtree_arena` using fixed-stride `64`-byte prefixes (`cell.substr(0, 64)`) and matched Mode `5` shared-arena subtrees (`0x00, 0x08`) only via fixed-position prefix probes. A single leading wrapper (`(1 + ...)` or shifted coefficient) shifted interior subtrees off fixed byte offsets.

`MARB` v2.3 (`axiom` `main` `2dbeec47cc3e01dc84429df610b5051721ec7d55`) upgrades shared-dictionary subtree mining and Mode `5` shared-arena matching strictly on the encoder/miner side with **zero wire-format or decoder changes**:

1. **Sub-Block Gear CDC Subtree Segmentation (`split_cell_cdc_subtrees`):** Cells of length `>= 48 B` are segmented into shift-resilient `38..192 B` chunks using a causal Gear rolling hash (`(fp & 0x1FULL) == 0`) snapped forward (`<= 24 B`) to mathematical expression delimiters (`')'`, `' '`, `'+'`, `'-'`, `','`, `'='`). Frequent repeated subtrees (`count >= 3`, ranked by `(count - 1) * (len - 5)`) populate `SharedDict::subtree_arena` (`<= 65,535 B`).
2. **12-Byte Anchor Probe into `subtree_arena`:** Mode `5` encoder indexes 12-byte anchors across `shared.subtree_arena` (`step = 4`, up to `4` candidate offsets per anchor) and emits standard `0x00, 0x08` + `u16_le(shared_off) + u8(ln)` (`ln >= 38`) copies at arbitrary interior cell offsets `i`.
3. **Wire Compatibility:** Both `"MSHD"` (`dict_version = 1`) and `"MRCS"` (`0x00, 0x08`) retain identical byte layouts and invariants, so all `MARB` v2.1/v2.2/v2.3 decoders interoperate losslessly.

---

## 13. `MARB` v2.4 Adaptive Dictionary Selection (`--dict-mode auto`) & Context-Preserving Thresholds (Zero Wire-Format Bump)

Audit of `MARB` v2.3 isolated two distinct causes of its small corpus-dependent `+0.14%..+1.1%` shift on homogeneous short-cell corpora:
1. Lowering `SharedSubtreeTable::kMinMatch` (`38 -> 28`) and `LongSubtreeTable::kMinMatch` (`28 -> 24`) broke Order-3 PPM-C arithmetic context chains on short cells (`~24..36 B`) where `4 B` `copy_params` + `2 B` escape overhead outweighed literal arithmetic coding.
2. Emitting `"MSHD"` header dictionaries on single-block streams (`lean_certs_held_500_v3`) or homogeneous tabular streams where `Block0Seed` (`DictMode = 3`, `0` `"MSHD"` header bytes) strictly dominates `PrefixHeaderDict` (`DictMode = 2`).

`MARB` v2.4 (`axiom` `main` `29ec28bb0684a5c1972573107f50f84565c3bf84`) resolves both strictly on the encoder side while preserving **100% `MARB` v2 wire compatibility**:
1. **Restored Context-Preserving Thresholds:** Restores `SharedSubtreeTable::kMinMatch = 38` and `LongSubtreeTable::kMinMatch = 28` while retaining `split_cell_cdc_subtrees` (`>= 38 B` delimiter-snapped Gear CDC chunks) for genuine medium/long repeated mathematical subtrees.
2. **Single-Block Header-Dictionary Bypass:** Whenever lookahead buffer segmentation finishes at EOF within a single chunk (`pending_chunks.size() <= 1`), `compress_marb_v2` automatically degrades `PrefixHeaderDict` / `GlobalHeaderDict` / `Auto` to `DictMode::kNone` (`0` redundant `"MSHD"` bytes).
3. **Encoder-Only `DictMode::kAuto` (`--dict-mode auto`):** On multi-block streams, `kAuto` deterministically trials `Block0Seed` vs `PrefixHeaderDict` on the already-buffered lookahead chunks `(chunk_0, chunk_1)` (`<= 2` chunks, `O(B)` bounded memory, `t=1 == t=8` deterministic) and emits standard wire `DictMode = 3` (`kBlock0Seed`) or `DictMode = 2` (`kPrefixHeaderDict`) — requiring zero decoder changes.
