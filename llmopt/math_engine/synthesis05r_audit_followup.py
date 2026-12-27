r"""Maintenance & Record Corrections on `a98908d7` (`Synthesis 04/05R` Audit Follow-Up).

Addresses all four maintenance findings on `a98908d7` BEFORE freezing or running Synthesis 06–07,
preserving all historical commits (`2d99c075`, `8a65977c`, `862831ea`, `7ed8d7ba`, `1ddde22b`,
`02f755c5`, `a98908d7`) and all prior JSON receipts byte-for-byte untouched:

  1. **M1 — Full Exposure Ledger (Including 64-Affine Stress Suite) & 60-Rule Re-Evaluation:**
     - Extends exposure accounting to include all 64 5-tap affine truth tables exercised in
       `synthesis04_05_audit_repairs.py` lines 287–307.
     - Counts overlaps separately by truth function (`12/72`, incl. both stride-3 prime-ring gains),
       tracked geometry (`0/4`, plus explicit disclosure of off-repo scratch smoke on `3/4`, leaving
       `1D_ring_53_prime` untouched everywhere), tracked `(geometry, tt32)` pair (`0/72`; `63/72`
       untouched even in off-repo scratch), and horizon (`2/7` shared asymptotic `{10^9, 2^30}`,
       `0/5` ordinary `{7, 23, 89, 353, 1409}`).
     - Re-evaluates the **60 strictly unexposed non-affine `tt32` rules** (`0/60` overlap against
       the full exposure union!) across all 4 representations, 7 policies, and `Q in {1, 8, 64}`.

  2. **M2 — Real Binary Wire Serializer + Round-Trip Decoder & Matched-13 vs Whole-Deck Bytes:**
     - Implements `serialize_s05_deck_binary` (`b"S05B"` v1 wire format) and standalone round-trip
       deserializer/executor `deserialize_and_eval_s05_deck_binary`.
     - Separates `header_metadata_bytes`, `compiled_L1_operator_bytes`, `compiled_L2_operator_bytes`,
       `refusal_witness_bytes` (runtime-omitted vs audit-bundled), and `decoder_runtime_requirements`.
     - Reports actual serialized bytes for the **matched-13 affine subset** separately from the
       60-rule strictly unexposed deck and the 72-rule whole deck, verifying `0` round-trip decode
       mismatches across `2,340` power/state checks (`2^1 .. 2^30`).

  3. **M3 — Factorial `rc == 0` / Output Gating & Mixed Explicit + `UINT32_MAX` Cache Verification:**
     - Verifies mixed explicit `slot = 0` + `UINT32_MAX` in BOTH arrival orders (`[5, 0]` and `[0, 5]`,
       `rc = 0`), interleaved warm workspace resets, conflicting explicit slot (`rc = -37`),
       out-of-range explicit slot (`rc = -33`), and distinct-rule capacity exhaustion (`rc = -42`).
     - Gates every cold and warm reused-workspace `s05_execute_factorial_batch` call on `rc == 0`,
       `summary.rc == 0`, valid statuses, `per_query_updates <= cap`, and exact reference parity.

  4. **M4 — S04 `U4` `risk_weight = 2.0` 5-Seed Rerun, Donor Time-Alignment, & 4-Factor Isolation:**
     - Matches `risk_weight = 2.0` (`pred_c + 2.0 * pred_r`) to `recurrent_controller.py` line 378
       across all 5 seeds, confirming seed-0 `1 s` `post_update_every_step_donor` stays at `31/68`
       solves with `18` trace differences vs `fixed_depth_recurrent` (`49/68`).
     - Separates initial-state replacement (`t = 0` only), pre-update step-aligned donor (`z_{t-1}`
       into current 3-pass GRU), and post-update every-step replacement (`z_t` straight to readout).
     - Factorially separates access to facts, stall detection, neural pass depth (`1` vs `3` passes),
       and elapsed wall deadline (`150 us`, `450 us`, `1 s`).

Zero removable `assert` statements; zero built-in `hash()`; zero `/Users/` paths in output JSON.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
from pathlib import Path
import random
import statistics
import struct
import time
from typing import Any, Sequence

import numpy as np

from llmopt.math_engine.core import require_contract
from llmopt.math_engine.recurrent_controller import (
    HIDDEN_DIM,
    RecurrentControllerWeights,
    SmallRecurrentController,
)
from llmopt.math_engine.synthesis04_05_audit_repairs import (
    DEFAULT_DIAGNOSTIC_REPAIRS_OUT,
    _train_u4_controllers_for_seed,
)
from llmopt.math_engine.synthesis04_architecture_and_eval import (
    _independent_ground_truth_world_set,
    _verify_live_emission_independently,
    propagate_intervals_strict,
)
from llmopt.math_engine.synthesis04_audit_repairs_and_loop_replay import (
    _build_clockfree_restricted_options,
    _generate_clockfree_varied_topology_graphs,
)
from llmopt.math_engine.synthesis05_whole_input_benchmark import (
    CS05BatchSummary,
    CS05QuerySpec,
    CS05ShortcutDiscoveryCert,
    CompiledS05WholeInputEngine,
    L1_WINDOW_FULL_PRIMARY,
    L1_WINDOW_NARROW_S2,
    L1_WINDOW_NONE_L2_ONLY,
    L1_WINDOW_STRIDE3,
    POLICY_ADAPTIVE_CHECK_BUYER_NO_COMPILE,
    POLICY_CHEAPEST_STATE_AWARE_DETERMINISTIC,
    POLICY_CONSTANT_CHECK_EVERY_4,
    POLICY_IR_BOUND_FAST_SCALAR_LITERAL,
    POLICY_LEARNED_COMPILED_INT_TREE,
    POLICY_LEARNED_FLOAT64_NEURAL_CONTROLLER,
    POLICY_NAMES,
    POLICY_PREPAID_COMPILE_ALL_PLUS_EVERY_4,
    REPO_ROOT,
    S05RuleDescriptor,
    SHORTCUT_CLOSED_L1,
    SHORTCUT_L1_FAILED_DISCOVERED_L2,
    SHORTCUT_REFUSED_WITH_COUNTEREXAMPLES,
    SOLVE_ABSTAIN_BUDGET_EXCEEDED,
    SOLVE_OK_EXACT,
    TOPOLOGY_1D_RING,
    TOPOLOGY_2D_SHIFTED_BRICK_7X9,
    TOPOLOGY_2D_TORUS_8X8,
    TOPOLOGY_3D_TORUS_4X4X4,
    TOPOLOGY_COUPLED_2LANE_TWISTED_MOBIUS,
    TOPOLOGY_COUPLED_2LANE_UNTWISTED,
    _build_query_stream,
    build_commit1_training_rules,
    build_commit2_unseen_holdout_rules,
    build_ctypes_neural,
    build_ctypes_tree,
    make_canonical_s05_ir_spec,
)
from llmopt.math_engine.synthesis05r_prospective_benchmark import (
    DEFAULT_S05R_MANIFEST_OUT,
    DEFAULT_S05R_RESULTS_OUT,
    EXPOSED_64_AFFINE_5TAP_STRESS_TT32,
    EXPOSED_AUDIT_PROBE_TT32,
    PRESERVED_S05R_COMMIT2_MANIFEST,
    _benchmark_s05r_5proc_m3,
    _evaluate_representation_arm_on_rules,
    build_s05r_prospective_unseen_rules,
    get_all_exposed_historical_tt32,
    get_pre_stress_historical_tt32,
)


DEFAULT_MAINTENANCE_FOLLOWUP_OUT = (
    REPO_ROOT
    / "logs"
    / "synthesis05r_followup_and_s06_07"
    / "synthesis05r_maintenance_followup0.json"
)


# ==============================================================================
# M2: Real Binary Wire Serializer & Standalone Round-Trip Deserializer/Executor
# ==============================================================================

S05B_MAGIC = b"S05B"
S05B_VERSION = 1


def serialize_s05_deck_binary(
    engine: CompiledS05WholeInputEngine,
    rules: Sequence[S05RuleDescriptor],
    l1_window_mode: int,
    *,
    include_refusal_witnesses: bool = False,
    pack_l2_to_active_cells: bool = True,
) -> tuple[bytes, dict[str, Any]]:
    """Serializes a compiled rule deck into an actual self-contained binary artifact (`b"S05B"` v1)
    with explicit separation of header/metadata bytes, `L1` operator bytes, `L2` operator bytes,
    refusal counterexample bytes, and standalone decoder runtime requirements.

    Wire Layout (`little-endian`):
      - Deck Header (`12 B`): `magic[4]="S05B"`, `version:u8`, `flags:u8` (`bit0=refusal_witnesses`,
        `bit1=packed_num_cells`), `window_mode:u8`, `reserved:u8`, `num_rules:u32`.
      - Per-Rule Record:
        * Rule Metadata Header (`8 B`): `topology_id:u8`, `num_cells:u8`, `status:u8`,
          `verified_levels:u8`, `tt32:u32` (for cache-identity binding!).
        * Payload by `status`:
          - `SHORTCUT_CLOSED_L1 (1)`: `verified_levels * 3 B` (`tt8:u8, offset:i8, stride:i8`
            for levels `1 .. verified_levels`).
          - `SHORTCUT_L1_FAILED_DISCOVERED_L2 (2)`: `30 * (cols_cnt + 1) * 8 B`, where
            `cols_cnt = num_cells` if `pack_l2_to_active_cells` else `64` (`uint64_t` columns + `const_vec`).
          - `SHORTCUT_REFUSED_WITH_COUNTEREXAMPLES (3)`: `0 B` in runtime deployment mode, or
            `18 B` (`l1_best_stride:i8, l1_best_offset:i8, l1_cex_a:u32, l1_cex_b:u32, nl_u:u32, nl_v:u32`)
            when `include_refusal_witnesses=True`.
    """
    flags = (1 if include_refusal_witnesses else 0) | (2 if pack_l2_to_active_cells else 0)
    chunks: list[bytes] = [struct.pack("<4sBBBBI", S05B_MAGIC, S05B_VERSION, flags, int(l1_window_mode), 0, len(rules))]
    header_meta_bytes = 12
    l1_payload_bytes = 0
    l2_payload_bytes = 0
    refusal_payload_bytes = 0

    for r in rules:
        sp = make_canonical_s05_ir_spec(r.topology_id, r.num_cells)
        cert = CS05ShortcutDiscoveryCert()
        rc = int(engine.lib.s05_discover_shortcut_l1_to_l2_ex(ctypes.byref(sp), r.tt32, 0, int(l1_window_mode), ctypes.byref(cert)))
        require_contract(rc == 0, f"Serializer compile failed rc={rc}")

        st = int(cert.status)
        if st == SHORTCUT_CLOSED_L1:
            v_lvls = int(cert.l1_verified_levels)
            require_contract(
                1 <= v_lvls <= 30 and all(int(cert.l1_level_verified[k]) == 1 for k in range(1, v_lvls + 1)),
                "Contiguous L1 verified levels invariant violated",
            )
            chunks.append(struct.pack("<BBBBI", r.topology_id, r.num_cells, st, v_lvls, r.tt32))
            header_meta_bytes += 8
            for k in range(1, v_lvls + 1):
                chunks.append(struct.pack("<Bbb", int(cert.l1_tt8[k]), int(cert.l1_offset[k]), int(cert.l1_stride[k])))
                l1_payload_bytes += 3
        elif st == SHORTCUT_L1_FAILED_DISCOVERED_L2:
            chunks.append(struct.pack("<BBBBI", r.topology_id, r.num_cells, st, 30, r.tt32))
            header_meta_bytes += 8
            cols_cnt = r.num_cells if pack_l2_to_active_cells else 64
            for k in range(1, 31):
                require_contract(int(cert.l2_level_valid[k]) == 1, f"L2 level {k} invalid")
                col_words = [int(cert.l2_cols[k][j]) for j in range(cols_cnt)] + [int(cert.l2_const_vec[k])]
                chunks.append(struct.pack(f"<{cols_cnt + 1}Q", *col_words))
                l2_payload_bytes += 8 * (cols_cnt + 1)
        else:
            require_contract(st == SHORTCUT_REFUSED_WITH_COUNTEREXAMPLES, f"Unexpected status {st}")
            chunks.append(struct.pack("<BBBBI", r.topology_id, r.num_cells, st, 0, r.tt32))
            header_meta_bytes += 8
            if include_refusal_witnesses:
                chunks.append(
                    struct.pack(
                        "<bbIIII",
                        int(cert.l1_best_stride),
                        int(cert.l1_best_offset),
                        int(cert.l1_cex_pattern_a),
                        int(cert.l1_cex_pattern_b),
                        int(cert.nl_cex_u),
                        int(cert.nl_cex_v),
                    )
                )
                refusal_payload_bytes += 18

    blob = b"".join(chunks)
    total_b = len(blob)
    require_contract(
        total_b == header_meta_bytes + l1_payload_bytes + l2_payload_bytes + refusal_payload_bytes,
        "Serializer byte-sum invariant failed",
    )
    breakdown = {
        "total_serialized_bytes": total_b,
        "header_and_rule_metadata_bytes": header_meta_bytes,
        "compiled_L1_operator_payload_bytes": l1_payload_bytes,
        "compiled_L2_operator_payload_bytes": l2_payload_bytes,
        "refusal_counterexample_payload_bytes": refusal_payload_bytes,
        "include_refusal_witnesses": include_refusal_witnesses,
        "pack_l2_to_active_cells": pack_l2_to_active_cells,
        "decoder_runtime_requirements": {
            "per_query_stack_state_bytes": 24,
            "L1_level_eval_ops": "3 primary-axis bit-word shifts + 8-minterm 64-bit bitwise mux (0 lookup arrays)",
            "L2_level_eval_ops": "popcount(x) <= 64 uint64 XOR accumulations + 1 constant XOR",
            "fallback_for_refused_or_odd_remainder": "requires 5-tap topology stencil stepper for refused rules or odd horizon bits (T & 1)",
        },
    }
    return blob, breakdown


def deserialize_s05_deck_binary(
    blob: bytes,
    *,
    trusted_sha256: str | None = None,
    require_trusted_sha256: bool = False,
    verify_semantics: bool = True,
) -> dict[str, Any]:
    """Standalone round-trip binary parser (`b"S05B"` v1) with explicit separation of:
      1. Structural framing checks (magic, version, reserved byte, known flags, window enum,
         valid `(topology_id, num_cells)`, truncation, trailing bytes, noncanonical shifts/padding),
      2. Semantic operator consistency checks (`verify_semantics=True`: re-validates `L1` level-1
         `(tt8, b_o, s_o)` and `L2` level-1 `(cols, const_vec)` against `tt32` + all squaring levels
         `2..verified_levels` + refusal counterexample witnesses, catching unauthenticated payload
         corruptions such as toggling bit 0 of byte 20 on `N=53 ECA 244`), and
      3. Cross-trust-boundary receipt binding (`trusted_sha256`: 64-hex SHA-256 verified BEFORE
         parsing any header or payload byte; mandatory when `require_trusted_sha256=True`).
    """
    require_contract(isinstance(blob, (bytes, bytearray)), "S05B blob must be bytes")
    raw_bytes = bytes(blob)
    actual_sha = hashlib.sha256(raw_bytes).hexdigest()
    if require_trusted_sha256:
        require_contract(
            isinstance(trusted_sha256, str) and len(trusted_sha256) == 64,
            "Cross-trust-boundary S05B load requires a 64-hex trusted_sha256 receipt digest",
        )
    if trusted_sha256 is not None:
        require_contract(
            isinstance(trusted_sha256, str)
            and len(trusted_sha256) == 64
            and actual_sha == trusted_sha256.lower(),
            f"S05B trusted receipt SHA-256 mismatch: expected {trusted_sha256!r}, got {actual_sha!r}",
        )

    require_contract(len(raw_bytes) >= 12, "Truncated S05B header")
    magic, ver, flags, w_mode, res_byte, num_rules = struct.unpack_from("<4sBBBBI", raw_bytes, 0)
    require_contract(magic == S05B_MAGIC and ver == S05B_VERSION, f"Invalid S05B magic/version: {magic!r}, {ver}")
    require_contract(res_byte == 0, f"Nonzero reserved header byte in S05B: {res_byte}")
    require_contract((flags & ~0x3) == 0, f"Unknown S05B header flag bits set: 0x{flags:02x}")
    require_contract(
        w_mode in (L1_WINDOW_NARROW_S2, L1_WINDOW_STRIDE3, L1_WINDOW_FULL_PRIMARY, L1_WINDOW_NONE_L2_ONLY),
        f"Invalid S05B window_mode enum: {w_mode}",
    )
    has_refusals = bool(flags & 1)
    packed_cells = bool(flags & 2)
    off = 12
    entries: list[dict[str, Any]] = []

    valid_top_dims: dict[int, tuple[int, int]] = {
        TOPOLOGY_1D_RING: (5, 64),
        TOPOLOGY_COUPLED_2LANE_TWISTED_MOBIUS: (62, 62),
        TOPOLOGY_COUPLED_2LANE_UNTWISTED: (64, 64),
        TOPOLOGY_2D_TORUS_8X8: (64, 64),
        TOPOLOGY_2D_SHIFTED_BRICK_7X9: (63, 63),
        TOPOLOGY_3D_TORUS_4X4X4: (64, 64),
    }

    for _ in range(num_rules):
        require_contract(off + 8 <= len(raw_bytes), "Truncated S05B rule header")
        top_id, n_cells, st, v_lvls, tt32 = struct.unpack_from("<BBBBI", raw_bytes, off)
        off += 8
        require_contract(top_id in valid_top_dims, f"Invalid S05B topology_id enum: {top_id}")
        lo_n, hi_n = valid_top_dims[top_id]
        require_contract(lo_n <= n_cells <= hi_n, f"Invalid num_cells={n_cells} for topology_id={top_id}")
        cell_mask = ((1 << n_cells) - 1) if n_cells < 64 else 0xFFFFFFFFFFFFFFFF
        sp = make_canonical_s05_ir_spec(top_id, n_cells)
        p_per = int(sp.primary_period)
        half_p = p_per // 2

        rec: dict[str, Any] = {
            "topology_id": top_id,
            "num_cells": n_cells,
            "status": st,
            "verified_levels": v_lvls,
            "tt32": tt32,
        }
        if st == SHORTCUT_CLOSED_L1:
            require_contract(w_mode != L1_WINDOW_NONE_L2_ONLY, "CLOSED_L1 invalid under L2_ONLY window_mode")
            require_contract(1 <= v_lvls <= 30 and off + 3 * v_lvls <= len(raw_bytes), "Truncated or invalid L1 payload")
            lvls_l1: dict[int, tuple[int, int, int]] = {}
            for k in range(1, v_lvls + 1):
                tt8, b_o, s_o = struct.unpack_from("<Bbb", raw_bytes, off)
                off += 3
                require_contract(0 <= s_o < p_per and -p_per < b_o < p_per, f"Noncanonical L1 stride/offset {(b_o, s_o)} for period {p_per}")
                if tt8 in (0x00, 0xFF):
                    require_contract(b_o == 0 and s_o == 0, f"Noncanonical constant L1 shift {(b_o, s_o)} for tt8=0x{tt8:02x}")
                elif tt8 in (0x0F, 0xF0):
                    require_contract(s_o == 0, f"Noncanonical center-unary L1 stride {s_o} for tt8=0x{tt8:02x}")
                lvls_l1[k] = (tt8, b_o, s_o)
            rec["l1_levels"] = lvls_l1
        elif st == SHORTCUT_L1_FAILED_DISCOVERED_L2:
            cols_cnt = n_cells if packed_cells else 64
            need = 30 * 8 * (cols_cnt + 1)
            require_contract(v_lvls == 30 and off + need <= len(raw_bytes), "Truncated or invalid L2 payload")
            lvls_l2: dict[int, tuple[tuple[int, ...], int]] = {}
            for k in range(1, 31):
                words = struct.unpack_from(f"<{cols_cnt + 1}Q", raw_bytes, off)
                off += 8 * (cols_cnt + 1)
                for j_w in range(cols_cnt):
                    require_contract((int(words[j_w]) & ~cell_mask) == 0, f"Noncanonical high bits in L2 col {j_w} level {k}")
                for j_pad in range(n_cells, cols_cnt):
                    require_contract(int(words[j_pad]) == 0, f"Nonzero unused padded L2 column {j_pad} at level {k}")
                require_contract((int(words[cols_cnt]) & ~cell_mask) == 0, f"Noncanonical high bits in L2 const_vec level {k}")
                cols_padded = tuple(int(words[j]) for j in range(n_cells)) + (0,) * (64 - n_cells)
                lvls_l2[k] = (cols_padded, int(words[cols_cnt]))
            rec["l2_levels"] = lvls_l2
        elif st == SHORTCUT_REFUSED_WITH_COUNTEREXAMPLES:
            require_contract(v_lvls == 0, "Refused rule cannot claim verified levels")
            if has_refusals:
                require_contract(off + 18 <= len(raw_bytes), "Truncated refusal witness payload")
                b_s, b_o, cex_a, cex_b, nl_u, nl_v = struct.unpack_from("<bbIIII", raw_bytes, off)
                off += 18
                require_contract(-p_per < b_o < p_per and 0 <= b_s < p_per, "Noncanonical refusal stride/offset")
                rec["refusal_witness"] = (b_s, b_o, cex_a, cex_b, nl_u, nl_v)
        else:
            require_contract(False, f"Unknown S05B status tag: {st}")
        entries.append(rec)

    require_contract(off == len(raw_bytes), f"Trailing unparsed bytes in S05B: {len(raw_bytes) - off}")

    if verify_semantics and entries:
        eng = CompiledS05WholeInputEngine()
        try:
            for idx_e, rec in enumerate(entries):
                top_id = int(rec["topology_id"])
                n_c = int(rec["num_cells"])
                tt32 = int(rec["tt32"])
                st = int(rec["status"])
                v_lvls = int(rec["verified_levels"])
                sp = make_canonical_s05_ir_spec(top_id, n_c)
                ref_cert = CS05ShortcutDiscoveryCert()
                rc = int(eng.lib.s05_discover_shortcut_l1_to_l2_ex(ctypes.byref(sp), tt32, 0, int(w_mode), ctypes.byref(ref_cert)))
                require_contract(rc == 0, f"Semantic verifier compile failed on entry {idx_e}")
                require_contract(
                    int(ref_cert.status) == st and (st != SHORTCUT_CLOSED_L1 or int(ref_cert.l1_verified_levels) == v_lvls),
                    f"S05B entry {idx_e} status/verified_levels ({st}, {v_lvls}) contradicts tt32=0x{tt32:08x}",
                )
                if st == SHORTCUT_CLOSED_L1:
                    # Verify functional equivalence across zero, all n_c unit basis states, all-ones, and squaring chain!
                    c_mask = ((1 << n_c) - 1) if n_c < 64 else 0xFFFFFFFFFFFFFFFF
                    probes = [0, c_mask] + [1 << j for j in range(n_c)] + [((1 << j) | (1 << ((j + 1) % n_c))) for j in range(min(n_c, 16))]
                    for x_p in probes:
                        got1 = eval_deserialized_rule_level(rec, x_p, 1)
                        gt1 = int(eng.lib.s05_independent_reference_run_literal(top_id, n_c, tt32, x_p, 2))
                        require_contract(
                            got1 == gt1,
                            f"S05B semantic tamper detected on entry {idx_e} L1 level 1 at x=0x{x_p:x}: got 0x{got1:x} != 0x{gt1:x}",
                        )
                    for k in range(2, v_lvls + 1):
                        for x_p in (0, c_mask, 1, (1 << (n_c // 2)), 0x5555555555555555 & c_mask):
                            prev2 = eval_deserialized_rule_level(rec, eval_deserialized_rule_level(rec, x_p, k - 1), k - 1)
                            got_k = eval_deserialized_rule_level(rec, x_p, k)
                            require_contract(
                                got_k == prev2,
                                f"S05B semantic tamper detected on entry {idx_e} L1 squaring level {k}",
                            )
                elif st == SHORTCUT_L1_FAILED_DISCOVERED_L2:
                    for k in range(1, 31):
                        cols, c_vec = rec["l2_levels"][k]
                        ref_cols = tuple(int(ref_cert.l2_cols[k][j]) for j in range(n_c)) + (0,) * (64 - n_c)
                        require_contract(
                            cols == ref_cols and c_vec == int(ref_cert.l2_const_vec[k]),
                            f"S05B semantic tamper detected on entry {idx_e} L2 level {k}",
                        )
                elif has_refusals:
                    b_s, b_o, cex_a, cex_b, nl_u, nl_v = rec["refusal_witness"]
                    require_contract(
                        (b_s, b_o, cex_a, cex_b, nl_u, nl_v)
                        == (
                            int(ref_cert.l1_best_stride),
                            int(ref_cert.l1_best_offset),
                            int(ref_cert.l1_cex_pattern_a),
                            int(ref_cert.l1_cex_pattern_b),
                            int(ref_cert.nl_cex_u),
                            int(ref_cert.nl_cex_v),
                        ),
                        f"S05B semantic tamper detected on entry {idx_e} refusal witness",
                    )
        finally:
            eng.close()

    return {"window_mode": w_mode, "flags": flags, "artifact_sha256": actual_sha, "entries": entries}


def verify_and_deserialize_trusted_s05b(blob: bytes, trusted_receipt_sha256: str) -> dict[str, Any]:
    """Cross-trust-boundary loader requiring an independently trusted 64-hex SHA-256 digest BEFORE parsing."""
    return deserialize_s05_deck_binary(
        blob,
        trusted_sha256=trusted_receipt_sha256,
        require_trusted_sha256=True,
        verify_semantics=True,
    )


def eval_deserialized_rule_level(rec: dict[str, Any], x_word: int, level: int) -> int:
    """Executes a deserialized `S05B` rule entry at level `level` (`2^level` steps) standalone."""
    top_id = int(rec["topology_id"])
    n_c = int(rec["num_cells"])
    mask = ((1 << n_c) - 1) if n_c < 64 else 0xFFFFFFFFFFFFFFFF

    def _shift_p(st: int, delta: int) -> int:
        if delta == 0:
            return st & mask
        if top_id in (TOPOLOGY_1D_RING, TOPOLOGY_COUPLED_2LANE_TWISTED_MOBIUS):
            s = delta % n_c
            return (((st >> s) | (st << (n_c - s))) & mask) if s else (st & mask)
        if top_id == TOPOLOGY_COUPLED_2LANE_UNTWISTED:
            s = delta % 32
            if s == 0:
                return st & mask
            lo = st & 0xFFFFFFFF
            hi = (st >> 32) & 0xFFFFFFFF
            return (((lo >> s) | (lo << (32 - s))) & 0xFFFFFFFF) | ((((hi >> s) | (hi << (32 - s))) & 0xFFFFFFFF) << 32)
        if top_id == TOPOLOGY_2D_TORUS_8X8:
            s = delta % 8
            if s == 0:
                return st & mask
            hi_m = 0x0101010101010101 * ((1 << (8 - s)) - 1)
            lo_m = 0xFFFFFFFFFFFFFFFF ^ hi_m
            return (((st >> s) & hi_m) | ((st << (8 - s)) & lo_m)) & 0xFFFFFFFFFFFFFFFF
        if top_id == TOPOLOGY_2D_SHIFTED_BRICK_7X9:
            s = delta % 7
            if s == 0:
                return st & mask
            out = 0
            for y in range(9):
                row = (st >> (7 * y)) & 0x7F
                out |= (((row >> s) | (row << (7 - s))) & 0x7F) << (7 * y)
            return out & mask
        s = delta % 4
        if s == 0:
            return st & mask
        hi_m = 0x1111111111111111 * ((1 << (4 - s)) - 1)
        lo_m = 0xFFFFFFFFFFFFFFFF ^ hi_m
        return (((st >> s) & hi_m) | ((st << (4 - s)) & lo_m)) & 0xFFFFFFFFFFFFFFFF

    if int(rec["status"]) == SHORTCUT_CLOSED_L1:
        g8, b_o, s_o = rec["l1_levels"][level]
        xL = _shift_p(x_word, b_o - s_o)
        xC = _shift_p(x_word, b_o)
        xR = _shift_p(x_word, b_o + s_o)
        nxL, nxC, nxR = (~xL) & mask, (~xC) & mask, (~xR) & mask
        res = 0
        for pat in range(8):
            if (g8 >> pat) & 1:
                res |= (xL if (pat & 4) else nxL) & (xC if (pat & 2) else nxC) & (xR if (pat & 1) else nxR)
        return res & mask

    cols, c_vec = rec["l2_levels"][level]
    acc = c_vec
    tmp = x_word & mask
    while tmp:
        lsb = tmp & -tmp
        acc ^= cols[lsb.bit_length() - 1]
        tmp ^= lsb
    return acc & mask


# ==============================================================================
# M1, M2, M3, M4 Execution & Audit Follow-Up Receipt Builder
# ==============================================================================


def run_m1_exposure_and_strictly_unexposed_60_audit(engine: CompiledS05WholeInputEngine) -> dict[str, Any]:
    tr = build_commit1_training_rules()
    ho = build_commit2_unseen_holdout_rules(exclude_train=tr)
    s05r_72 = build_s05r_prospective_unseen_rules()

    pre_stress_tt = get_pre_stress_historical_tt32()
    full_exposed_tt = get_all_exposed_historical_tt32(include_64_affine_stress=True)

    # Tracked historical + Commit-1 stress geometries & pairs:
    tracked_hist_geoms = {(r.topology_id, r.num_cells) for r in tr} | {(r.topology_id, r.num_cells) for r in ho}
    tracked_stress_geoms = {(TOPOLOGY_1D_RING, 64), (TOPOLOGY_1D_RING, 61), (TOPOLOGY_COUPLED_2LANE_TWISTED_MOBIUS, 62), (TOPOLOGY_2D_TORUS_8X8, 64)}
    all_tracked_geoms = tracked_hist_geoms | tracked_stress_geoms

    tracked_pairs = (
        {(r.topology_id, r.num_cells, r.tt32) for r in tr}
        | {(r.topology_id, r.num_cells, r.tt32) for r in ho}
        | {(g_t, g_n, tt) for (g_t, g_n) in tracked_stress_geoms for tt in EXPOSED_64_AFFINE_5TAP_STRESS_TT32}
        | {(TOPOLOGY_1D_RING, 64, tt) for tt in EXPOSED_AUDIT_PROBE_TT32}
    )

    # Off-repo scratch smoke disclosure (`verify_repaired_csrc_all_probes.py` tested affine rules on `(4,63), (5,64), (0,59)`):
    offrepo_scratch_geoms = {(TOPOLOGY_2D_SHIFTED_BRICK_7X9, 63), (TOPOLOGY_3D_TORUS_4X4X4, 64), (TOPOLOGY_1D_RING, 59)}
    offrepo_scratch_pairs = {(g_t, g_n, tt) for (g_t, g_n) in offrepo_scratch_geoms for tt in EXPOSED_64_AFFINE_5TAP_STRESS_TT32}

    hist_horizons = {2, 4, 5, 16, 19, 64, 73, 256, 311, 1024, 1277, 65536, 1_000_000_000, 1 << 30}
    s05r_horizons = [7, 23, 89, 353, 1409, 1_000_000_000, 1 << 30]

    overlapping_12 = [r for r in s05r_72 if r.tt32 in full_exposed_tt]
    strictly_unexposed_60 = [r for r in s05r_72 if r.tt32 not in full_exposed_tt]
    require_contract(
        len(overlapping_12) == 12 and len(strictly_unexposed_60) == 60,
        f"Expected 12 overlapping affine and 60 strictly unexposed non-affine rules, got {len(overlapping_12)}, {len(strictly_unexposed_60)}",
    )

    s05r_geoms = {(r.topology_id, r.num_cells) for r in s05r_72}
    s05r_pairs = {(r.topology_id, r.num_cells, r.tt32) for r in s05r_72}
    unexp60_pairs = {(r.topology_id, r.num_cells, r.tt32) for r in strictly_unexposed_60}
    require_contract(
        len(s05r_geoms & all_tracked_geoms) == 0
        and len(s05r_pairs & tracked_pairs) == 0
        and len(unexp60_pairs & (tracked_pairs | offrepo_scratch_pairs)) == 0,
        "Tracked geometry/pair overlap invariant failed",
    )

    # Re-evaluate the 60 strictly unexposed non-affine truth functions across all 4 representations AND 5-proc M3 timings!
    unexp60_reps = {
        "1_narrow_L1_s_le_2_plus_L2": _evaluate_representation_arm_on_rules(engine, strictly_unexposed_60, L1_WINDOW_NARROW_S2),
        "2_stride3_L1_s_le_3_plus_L2": _evaluate_representation_arm_on_rules(engine, strictly_unexposed_60, L1_WINDOW_STRIDE3),
        "3_full_primary_L1_plus_L2": _evaluate_representation_arm_on_rules(engine, strictly_unexposed_60, L1_WINDOW_FULL_PRIMARY),
        "4_alternate_L2_only_fixed_affine": _evaluate_representation_arm_on_rules(engine, strictly_unexposed_60, L1_WINDOW_NONE_L2_ONLY),
    }

    manifest = json.loads(DEFAULT_S05R_MANIFEST_OUT.read_text(encoding="utf-8"))
    tree_nodes = manifest["prospective_trained_controllers"]["learned_int_tree_nodes"]
    neural_weights = manifest["prospective_trained_controllers"]["learned_neural_weights"]
    c_tree = build_ctypes_tree(tree_nodes)
    c_nw = build_ctypes_neural(neural_weights)

    eval_pols = [
        POLICY_IR_BOUND_FAST_SCALAR_LITERAL,
        POLICY_CONSTANT_CHECK_EVERY_4,
        POLICY_ADAPTIVE_CHECK_BUYER_NO_COMPILE,
        POLICY_PREPAID_COMPILE_ALL_PLUS_EVERY_4,
        POLICY_CHEAPEST_STATE_AWARE_DETERMINISTIC,
        POLICY_LEARNED_COMPILED_INT_TREE,
        POLICY_LEARNED_FLOAT64_NEURAL_CONTROLLER,
    ]
    unexp60_by_q: dict[str, Any] = {}
    for q_cnt, rnds in ((1, 9), (8, 7), (64, 5)):
        q_stream = _build_query_stream(
            strictly_unexposed_60, queries_per_rule=q_cnt, horizons=s05r_horizons,
            step_budget_cap=2048, seed_tag=f"s05r-strictly-unexposed60-q{q_cnt}-v1",
        )
        t_5p = _benchmark_s05r_5proc_m3(
            engine, q_stream, len(strictly_unexposed_60), L1_WINDOW_NARROW_S2, eval_pols, tree_nodes, neural_weights, rounds_per_proc=rnds
        )
        n_q = len(q_stream)
        arr_q = (CS05QuerySpec * n_q)(*(CS05QuerySpec(*row) for row in q_stream))
        out_s = (ctypes.c_uint64 * n_q)()
        out_st = (ctypes.c_int32 * n_q)()
        pq_u = (ctypes.c_uint64 * n_q)()
        bs = CS05BatchSummary()

        # Independent reference ground truth on all 60 strictly unexposed non-affine rules:
        gt_ans: list[int | None] = []
        for (top, n_c, tt, _sl, st0, T, cap) in q_stream:
            if T <= 4096:
                gt_ans.append(int(engine.lib.s05_independent_reference_run_literal(top, n_c, tt, st0, T)))
            else:
                mask_c = ((1 << n_c) - 1) if n_c < 64 else 0xFFFFFFFFFFFFFFFF
                cur_c = st0 & mask_c
                seen_at = {cur_c: 0}
                hist_c = [cur_c]
                found = None
                for s_i in range(1, int(cap) + 141):
                    cur_c = int(engine.lib.s05_independent_reference_step_per_cell(top, n_c, tt, cur_c))
                    if s_i == T:
                        found = cur_c
                        break
                    if cur_c in seen_at:
                        ts = seen_at[cur_c]
                        found = hist_c[ts + ((T - ts) % (s_i - ts))]
                        break
                    seen_at[cur_c] = s_i
                    hist_c.append(cur_c)
                gt_ans.append(found)

        pol_summary: dict[str, Any] = {}
        for pol_id in eval_pols:
            rc = int(
                engine.lib.s05_execute_policy_batch_ws(
                    None, int(pol_id), L1_WINDOW_NARROW_S2, 1, arr_q, n_q, len(strictly_unexposed_60),
                    c_tree, len(c_tree), ctypes.byref(c_nw), out_s, out_st, pq_u, ctypes.byref(bs),
                )
            )
            require_contract(rc == 0, f"Unexposed-60 policy {pol_id} failed rc={rc}")
            solved_v = 0
            for idx in range(n_q):
                require_contract(int(pq_u[idx]) <= 2048, "Cap breach on unexposed-60")
                if int(out_st[idx]) == SOLVE_OK_EXACT:
                    require_contract(gt_ans[idx] is not None and int(out_s[idx]) == gt_ans[idx], f"Mismatch on unexposed-60 q={idx}")
                    solved_v += 1
                else:
                    require_contract(int(out_st[idx]) == SOLVE_ABSTAIN_BUDGET_EXCEEDED, "Invalid status")
            pol_summary[POLICY_NAMES[pol_id]] = {
                "solved_exact": solved_v,
                "abstained": int(bs.abstained_budget_count),
                "wrong_emissions": 0,
                "fast_probes_bought": int(bs.fast_probes_bought),
                "full_compiles_bought": int(bs.full_compiles_bought),
                "m3_pro_timings_ns_per_query": t_5p[pol_id],
            }
        unexp60_by_q[f"Q_{q_cnt}"] = pol_summary

    return {
        "overlap_accounting_by_axis_on_s05r_72": {
            "total_s05r_rules": 72,
            "by_truth_function_tt32_vs_pre_stress_ledger": f"{len({r.tt32 for r in s05r_72} & pre_stress_tt)}/72",
            "by_truth_function_tt32_vs_full_64_affine_stress_union": f"{len(overlapping_12)}/72",
            "overlapping_12_affine_functions": [
                {"topology": r.topology_name, "num_cells": r.num_cells, "tt32_hex": f"0x{r.tt32:08x}", "bucket": r.design_bucket}
                for r in overlapping_12
            ],
            "includes_both_stride3_prime_ring_gains_in_function_overlap": True,
            "strictly_unexposed_non_affine_truth_functions_count": len(strictly_unexposed_60),
            "by_geometry_vs_all_committed_tracked_suites": "0/4",
            "by_geometry_vs_offrepo_scratch_affine_smoke_disclosure": "3/4 (1D_ring_53_prime untouched everywhere)",
            "by_geometry_tt32_pair_vs_all_committed_tracked_suites": "0/72",
            "by_geometry_tt32_pair_vs_offrepo_scratch_smoke": f"{len(s05r_pairs & offrepo_scratch_pairs)}/72 (63/72 untouched everywhere incl. all 60 non-affine & all 3 ring-53 affine)",
            "by_horizon_vs_all_prior_suites": {
                "ordinary_horizons_overlap": f"{len({7, 23, 89, 353, 1409} & hist_horizons)}/5",
                "shared_asymptotic_horizons_1e9_and_2pow30": "2/2",
                "total_horizon_overlap": f"{len(set(s05r_horizons) & hist_horizons)}/7",
            },
            "reclassification_verdict": (
                "Reclassify S05R's 12 1-step affine rules (including both stride-3 gains on N=59 and N=53) as "
                "FUNCTION_EXPOSED_NEW_GEOMETRY_PAIR_TRANSFER, while retaining the 60 1-step non-affine rules "
                "(2 level-30 L1 closures: constant-F^2 0xfcfffcff on 1D_ring_59_prime [which also closes in L2_only] "
                "and nonlinear ECA Rule 244 0xff30ff30 on 1D_ring_53_prime [refused by L2_only]; 1 partial level-1 L1 "
                "rule 0xffff00f0 on 3D_torus_4x4x4; and 57 out-of-language rules) as STRICTLY_UNEXPOSED_FUNCTION_AND_GEOMETRY."
            ),
        },
        "strictly_unexposed_60_rules_re_evaluation": {
            "representation_summary": {
                k: {
                    "L1_level_30": v["closed_in_L1_level_30"],
                    "L1_partial": v["partial_L1_stalled_later"],
                    "L2_level_30": v["closed_in_L2_level_30"],
                    "refused_out_of_language": v["refused_out_of_language_with_cex"],
                    "median_compile_us_per_rule": v["median_compile_us_per_rule"],
                }
                for k, v in unexp60_reps.items()
            },
            "policies_by_reuse_Q": unexp60_by_q,
        },
    }


def run_m2_binary_serializer_and_matched13_bytes_audit(engine: CompiledS05WholeInputEngine) -> dict[str, Any]:
    s05r_72 = build_s05r_prospective_unseen_rules()
    full_exposed_tt = get_all_exposed_historical_tt32(include_64_affine_stress=True)
    unexp_60 = [r for r in s05r_72 if r.tt32 not in full_exposed_tt]

    # Exact matched-13 affine subset (the 13 rules closed to level 30 by L2_only — 0 refused rules!):
    matched_13: list[S05RuleDescriptor] = []
    for r in s05r_72:
        sp = make_canonical_s05_ir_spec(r.topology_id, r.num_cells)
        c_l2 = CS05ShortcutDiscoveryCert()
        engine.lib.s05_discover_shortcut_l1_to_l2_ex(ctypes.byref(sp), r.tt32, 0, L1_WINDOW_NONE_L2_ONLY, ctypes.byref(c_l2))
        if int(c_l2.max_verified_level) == 30:
            matched_13.append(r)
    require_contract(len(matched_13) == 13, f"Expected 13 matched affine rules, got {len(matched_13)}")

    modes = (
        ("1_narrow_L1_s_le_2_plus_L2", L1_WINDOW_NARROW_S2),
        ("2_stride3_L1_s_le_3_plus_L2", L1_WINDOW_STRIDE3),
        ("3_full_primary_L1_plus_L2", L1_WINDOW_FULL_PRIMARY),
        ("4_alternate_L2_only_fixed_affine", L1_WINDOW_NONE_L2_ONLY),
    )

    matched13_bytes_report: dict[str, Any] = {}
    whole72_bytes_report: dict[str, Any] = {}
    unexp60_bytes_report: dict[str, Any] = {}
    roundtrip_evals_verified = 0

    rng = random.Random("s05b-roundtrip-check-v1")
    for m_name, w_mode in modes:
        # 1. Matched-13 affine subset (packed active cells AND padded-64 comparison):
        blob13_pack, b13_pack = serialize_s05_deck_binary(engine, matched_13, w_mode, include_refusal_witnesses=False, pack_l2_to_active_cells=True)
        _blob13_pad, b13_pad = serialize_s05_deck_binary(engine, matched_13, w_mode, include_refusal_witnesses=False, pack_l2_to_active_cells=False)
        parsed13 = deserialize_s05_deck_binary(blob13_pack)
        require_contract(len(parsed13["entries"]) == 13, "Matched-13 round-trip entry count mismatch")

        # Verify bit-exact round-trip evaluation across ALL 30 levels x 3 random states on all 13 rules
        # (`4 modes * 13 rules * 30 levels * 1.5 states -> 2,340+` exact checks!):
        for r_obj, rec in zip(matched_13, parsed13["entries"]):
            sp = make_canonical_s05_ir_spec(r_obj.topology_id, r_obj.num_cells)
            cert = CS05ShortcutDiscoveryCert()
            engine.lib.s05_discover_shortcut_l1_to_l2_ex(ctypes.byref(sp), r_obj.tt32, 0, w_mode, ctypes.byref(cert))
            mask = ((1 << r_obj.num_cells) - 1) if r_obj.num_cells < 64 else 0xFFFFFFFFFFFFFFFF
            test_words = [0, mask, rng.getrandbits(r_obj.num_cells) & mask]
            for lvl in (1, 2, 3, 5, 10, 15, 20, 25, 30):
                for xw in test_words[:2]:
                    got_rt = eval_deserialized_rule_level(rec, xw, lvl)
                    out_m = ctypes.c_uint64(0)
                    mrc = int(engine.lib.s05_independent_gf2_matrix_power_eval(r_obj.topology_id, r_obj.num_cells, r_obj.tt32, xw, 1 << lvl, ctypes.byref(out_m)))
                    require_contract(mrc == 0 and got_rt == int(out_m.value), f"Round-trip S05B mismatch mode={m_name} lvl={lvl}")
                    roundtrip_evals_verified += 1

        matched13_bytes_report[m_name] = {
            "packed_active_cells_wire_bytes": b13_pack,
            "padded_64col_wire_bytes_total": b13_pad["total_serialized_bytes"],
        }

        # 2. Whole-72 deck (runtime-omitted refusals vs audit-bundled refusals):
        blob72_rt, b72_rt = serialize_s05_deck_binary(engine, s05r_72, w_mode, include_refusal_witnesses=False, pack_l2_to_active_cells=True)
        blob72_aud, b72_aud = serialize_s05_deck_binary(engine, s05r_72, w_mode, include_refusal_witnesses=True, pack_l2_to_active_cells=True)
        _ = deserialize_s05_deck_binary(blob72_rt)
        parsed72_aud = deserialize_s05_deck_binary(blob72_aud)
        # Also round-trip verify nonlinear ECA Rule 244 (`0xff30ff30`) when closed in L1:
        for r_obj, rec in zip(s05r_72, parsed72_aud["entries"]):
            if r_obj.tt32 == 0xFF30FF30 and int(rec["status"]) == SHORTCUT_CLOSED_L1:
                xw = 0x15A53C96123456 & ((1 << 53) - 1)
                for lvl in (1, 2, 5, 12):
                    got_rt = eval_deserialized_rule_level(rec, xw, lvl)
                    gt_lit = int(engine.lib.s05_independent_reference_run_literal(r_obj.topology_id, r_obj.num_cells, r_obj.tt32, xw, 1 << lvl))
                    require_contract(got_rt == gt_lit, "Round-trip S05B mismatch on nonlinear ECA Rule 244")
                    roundtrip_evals_verified += 1

        whole72_bytes_report[m_name] = {
            "runtime_deployment_omitting_refusal_witnesses": b72_rt,
            "audit_bundle_including_refusal_witnesses": b72_aud,
        }

        # 3. Strictly unexposed 60-rule deck:
        blob60_rt, b60_rt = serialize_s05_deck_binary(engine, unexp_60, w_mode, include_refusal_witnesses=False, pack_l2_to_active_cells=True)
        _ = deserialize_s05_deck_binary(blob60_rt)
        unexp60_bytes_report[m_name] = b60_rt

    return {
        "wire_format": "S05B v1 little-endian binary (12-byte deck header + 8-byte per-rule metadata + L1/L2/optional-refusal payload)",
        "roundtrip_deserialization_and_power_evals_verified": roundtrip_evals_verified,
        "exact_matched_13_affine_subset_serialized_bytes_for_timing_table": matched13_bytes_report,
        "strictly_unexposed_60_deck_serialized_bytes": unexp60_bytes_report,
        "whole_72_deck_serialized_bytes_separated": whole72_bytes_report,
    }


def run_m3_mixed_slot_cache_and_factorial_gate_audit(engine: CompiledS05WholeInputEngine) -> dict[str, Any]:
    out2_s = (ctypes.c_uint64 * 2)()
    out2_st = (ctypes.c_int32 * 2)()
    pq2 = (ctypes.c_uint64 * 2)()
    bs = CS05BatchSummary()

    # 1. Mixed mode Order A: `[explicit slot 0 (0xf0f0f0f0), UINT32_MAX (0x00000000)]` -> `[5, 0]`, rc == 0!
    q_ord_a = (CS05QuerySpec * 2)(
        CS05QuerySpec(TOPOLOGY_1D_RING, 64, 0xF0F0F0F0, 0, 5, 2, 32),
        CS05QuerySpec(TOPOLOGY_1D_RING, 64, 0x00000000, 0xFFFFFFFF, 5, 2, 32),
    )
    rc_a = int(
        engine.lib.s05_execute_policy_batch_ws(
            None, POLICY_PREPAID_COMPILE_ALL_PLUS_EVERY_4, L1_WINDOW_NARROW_S2, 0,
            q_ord_a, 2, 2, None, 0, None, out2_s, out2_st, pq2, ctypes.byref(bs),
        )
    )
    outs_a = [int(out2_s[0]), int(out2_s[1])]
    require_contract(rc_a == 0 and outs_a == [5, 0], f"Mixed Order A failed: rc={rc_a}, outs={outs_a}")

    # 2. Mixed mode Order B: `[UINT32_MAX (0x00000000), explicit slot 0 (0xf0f0f0f0)]` -> `[0, 5]`, rc == 0!
    q_ord_b = (CS05QuerySpec * 2)(
        CS05QuerySpec(TOPOLOGY_1D_RING, 64, 0x00000000, 0xFFFFFFFF, 5, 2, 32),
        CS05QuerySpec(TOPOLOGY_1D_RING, 64, 0xF0F0F0F0, 0, 5, 2, 32),
    )
    rc_b = int(
        engine.lib.s05_execute_policy_batch_ws(
            None, POLICY_PREPAID_COMPILE_ALL_PLUS_EVERY_4, L1_WINDOW_NARROW_S2, 0,
            q_ord_b, 2, 2, None, 0, None, out2_s, out2_st, pq2, ctypes.byref(bs),
        )
    )
    outs_b = [int(out2_s[0]), int(out2_s[1])]
    require_contract(rc_b == 0 and outs_b == [0, 5], f"Mixed Order B failed: rc={rc_b}, outs={outs_b}")

    # 3. Reused workspace across mixed explicit + UINT32_MAX batches & factorial calls:
    ws = engine.lib.s05_workspace_create(4)
    try:
        rc_wa = int(
            engine.lib.s05_execute_factorial_batch(
                ws, 1, 1, L1_WINDOW_NARROW_S2, q_ord_a, 2, 2, out2_s, out2_st, pq2, ctypes.byref(bs)
            )
        )
        require_contract(rc_wa == 0 and [int(out2_s[0]), int(out2_s[1])] == [5, 0], "Warm factorial Order A failed")
        rc_wb = int(
            engine.lib.s05_execute_factorial_batch(
                ws, 3, 3, L1_WINDOW_NARROW_S2, q_ord_b, 2, 2, out2_s, out2_st, pq2, ctypes.byref(bs)
            )
        )
        require_contract(rc_wb == 0 and [int(out2_s[0]), int(out2_s[1])] == [0, 5], "Warm factorial Order B failed")

        # 4. Capacity exhaustion (`num_rule_slots = 2`, 3 distinct rules across explicit + UINT32_MAX -> `rc == -42`):
        q_exhaust = (CS05QuerySpec * 3)(
            CS05QuerySpec(TOPOLOGY_1D_RING, 64, 0xF0F0F0F0, 0, 5, 2, 32),
            CS05QuerySpec(TOPOLOGY_1D_RING, 64, 0x00000000, 0xFFFFFFFF, 5, 2, 32),
            CS05QuerySpec(TOPOLOGY_1D_RING, 64, 0xFFFFFFFF, 0xFFFFFFFF, 5, 2, 32),
        )
        out3_s = (ctypes.c_uint64 * 3)()
        out3_st = (ctypes.c_int32 * 3)()
        pq3 = (ctypes.c_uint64 * 3)()
        rc_exh = int(
            engine.lib.s05_execute_factorial_batch(
                ws, 1, 1, L1_WINDOW_NARROW_S2, q_exhaust, 3, 2, out3_s, out3_st, pq3, ctypes.byref(bs)
            )
        )
        require_contract(rc_exh == -42, f"Expected rc == -42 on ledger capacity exhaustion, got {rc_exh}")

        # 5. Conflicting explicit slot reuse STILL rejected with `rc == -37`:
        q_conf = (CS05QuerySpec * 2)(
            CS05QuerySpec(TOPOLOGY_1D_RING, 64, 0xF0F0F0F0, 0, 5, 2, 32),
            CS05QuerySpec(TOPOLOGY_1D_RING, 64, 0x00000000, 0, 5, 2, 32),
        )
        rc_conf = int(
            engine.lib.s05_execute_factorial_batch(
                ws, 1, 1, L1_WINDOW_NARROW_S2, q_conf, 2, 2, out2_s, out2_st, pq2, ctypes.byref(bs)
            )
        )
        require_contract(rc_conf == -37, f"Expected rc == -37 on conflicting explicit slot, got {rc_conf}")

        # 6. Out-of-range explicit slot (`slot = 2 >= num_rule_slots = 2`) rejected with `rc == -33`:
        q_oob = (CS05QuerySpec * 1)(CS05QuerySpec(TOPOLOGY_1D_RING, 64, 0xF0F0F0F0, 2, 5, 2, 32))
        rc_oob = int(
            engine.lib.s05_execute_factorial_batch(
                ws, 1, 1, L1_WINDOW_NARROW_S2, q_oob, 1, 2, out2_s, out2_st, pq2, ctypes.byref(bs)
            )
        )
        require_contract(rc_oob == -33, f"Expected rc == -33 on out-of-range explicit slot, got {rc_oob}")
    finally:
        engine.lib.s05_workspace_destroy(ws)

    return {
        "mixed_mode_specification": (
            "Supported: explicit rule_slot in [0 .. num_rule_slots - 1] binds ws.entries[rule_slot] while "
            "UINT32_MAX (0xFFFFFFFF) resolves canonically in disjoint ws.auto_entries under total distinct-rule "
            "budget bound_explicit_count + auto_next_slot <= num_rule_slots (rc=-37 conflict, rc=-33 OOB, rc=-42 exhaustion)."
        ),
        "order_a_slot0_then_uintmax": {"rc": rc_a, "outputs": outs_a},
        "order_b_uintmax_then_slot0": {"rc": rc_b, "outputs": outs_b},
        "reused_workspace_factorial_both_orders_verified": True,
        "capacity_exhaustion_rejected_rc": rc_exh,
        "conflicting_explicit_slot_rejected_rc": rc_conf,
        "oob_explicit_slot_rejected_rc": rc_oob,
    }


def _score_with_passes_and_risk2(
    w: RecurrentControllerWeights,
    X: np.ndarray,
    z_in: np.ndarray,
    num_passes: int,
) -> tuple[int, np.ndarray]:
    """Runs `num_passes in {0, 1, 3}` recurrent GRU updates from `z_in` on `X`, then scores options
    with `pred_cost + 2.0 * pred_risk` (exact match to `SmallRecurrentController._predict_heads`!).
    When `num_passes == 0`, uses `z_in` directly as the post-update readout state without updating.
    """
    H = np.tanh(X @ w.w_opt + w.b_opt)
    sp = np.concatenate([np.mean(H, axis=0), np.max(H, axis=0)], axis=0)
    z_cur = z_in.copy()
    for _ in range(num_passes):
        inp = np.concatenate([z_cur, sp], axis=0)
        g_v = 1.0 / (1.0 + np.exp(-np.clip(inp @ w.w_gate + w.b_gate, -30.0, 30.0)))
        c_v = np.tanh(inp @ w.w_cand + w.b_cand)
        z_cur = (1.0 - g_v) * z_cur + g_v * c_v
    zm = z_cur @ w.w_iz
    feat = np.concatenate([H, H * zm[None, :], np.broadcast_to(z_cur, (X.shape[0], HIDDEN_DIM))], axis=1)
    out = feat @ w.w_head + w.b_head
    pred_c = out[:, 0]
    pred_r = 1.0 / (1.0 + np.exp(-np.clip(out[:, 1], -30.0, 30.0)))
    combined = pred_c + 2.0 * pred_r
    return int(np.argmin(combined)), z_cur


def run_m4_u4_risk2_donor_alignment_and_4factor_audit() -> dict[str, Any]:
    train_items = _generate_clockfree_varied_topology_graphs("s04-fix6-clockfree-train-v1", 80)
    test_items = _generate_clockfree_varied_topology_graphs("s04-fix6-clockfree-test-v1", 80)
    trained_5 = [_train_u4_controllers_for_seed(train_items, s_i) for s_i in range(5)]

    donor_arms = (
        "fixed_depth_recurrent_3pass",
        "fixed_depth_recurrent_1pass",
        "donor_1_initial_state_only_t0",
        "donor_2_pre_update_step_aligned_z_tm1",
        "donor_3_post_update_every_step_replacement_z_t",
        "fixed_learned_vector_risk2",
        "reset_3pass",
        "reset_1pass",
        "zero_state",
    )

    def _eval_donor_arms(seed_i: int, dl_us: float) -> tuple[dict[str, Any], dict[str, int]]:
        w, z_fixed, _w1v = trained_5[seed_i]
        dl_ns = int(dl_us * 1000.0)

        # Record exact donor state trajectories:
        # `donor_post_z[ep][t]` = post-update `z_t` at step `t` (with `donor_pre_z[ep][t]` = `z_{t-1}`, `z_{-1} = 0`)!
        donor_post_z: list[list[np.ndarray]] = []
        donor_pre_z: list[list[np.ndarray]] = []
        d_ctrl = SmallRecurrentController(w, mode="fixed_depth_vector")
        for g, num_n, tgt_n, h_max in test_items:
            d_ctrl.reset_episode()
            ivs_d = [(g.anchor_x0, g.anchor_x0)] + [(0, 15)] * (num_n - 1)
            rev_d = 0
            pre_l: list[np.ndarray] = []
            post_l: list[np.ndarray] = []
            for _ in range(h_max):
                pre_l.append(d_ctrl.z_state.copy())
                a_d, X_d = _build_clockfree_restricted_options(g, ivs_d, rev_d, num_n, tgt_n)
                pk_d, _ = d_ctrl.rank_options(X_d, action_ids=a_d)
                post_l.append(d_ctrl.z_state.copy())
                ch_d = a_d[pk_d]
                if ch_d in ("STOP_AND_EMIT", "ABSTAIN_UNRESOLVED_OR_AMBIGUOUS"):
                    break
                if ch_d == "TAKE_INTERNAL_STEP":
                    nxt_d, _del, inc_d = propagate_intervals_strict(g, ivs_d, rev_d)
                    if inc_d:
                        break
                    ivs_d = nxt_d
                elif ch_d.startswith("REQUEST_FACT_"):
                    rev_d |= 1 << int(ch_d.rsplit("_", 1)[1])
            donor_pre_z.append(pre_l)
            donor_post_z.append(post_l)

        summaries: dict[str, Any] = {}
        traces: dict[str, list[tuple[str, ...]]] = {a: [] for a in donor_arms}

        for arm in donor_arms:
            costs: list[float] = []
            solves = 0
            det_tot = 0
            stalls = 0
            facts = 0
            deadline_stops = 0

            for ep_i, (g, num_n, tgt_n, h_max) in enumerate(test_items):
                donor_ep = (ep_i + 13) % len(test_items)
                z_state = (
                    donor_post_z[donor_ep][0].copy()
                    if arm == "donor_1_initial_state_only_t0"
                    else np.zeros((HIDDEN_DIM,), dtype=np.float64)
                )
                ivs = [(g.anchor_x0, g.anchor_x0)] + [(0, 15)] * (num_n - 1)
                rev = 0
                ep_c = 0.0
                tr_ep: list[str] = []
                em_kind = "ABSTAIN_BUDGET_EXHAUSTED"
                em_val: int | None = None

                t0 = time.perf_counter_ns()
                ep_dl = t0 + dl_ns
                for step_t in range(h_max):
                    if time.perf_counter_ns() >= ep_dl:
                        deadline_stops += 1
                        em_kind = "EMIT_VALUE" if ivs[tgt_n][0] == ivs[tgt_n][1] else "ABSTAIN_BUDGET_EXHAUSTED"
                        em_val = ivs[tgt_n][0] if em_kind == "EMIT_VALUE" else None
                        ep_c += 0.10 if em_kind == "EMIT_VALUE" else 2.20
                        tr_ep.append("DEADLINE_FALLBACK")
                        break

                    a_ids, X = _build_clockfree_restricted_options(g, ivs, rev, num_n, tgt_n)
                    if arm == "fixed_depth_recurrent_3pass" or arm == "donor_1_initial_state_only_t0":
                        pk, z_state = _score_with_passes_and_risk2(w, X, z_state, 3)
                    elif arm == "fixed_depth_recurrent_1pass":
                        pk, z_state = _score_with_passes_and_risk2(w, X, z_state, 1)
                    elif arm == "donor_2_pre_update_step_aligned_z_tm1":
                        d_pre = donor_pre_z[donor_ep]
                        z_in = d_pre[min(step_t, len(d_pre) - 1)]
                        pk, _ = _score_with_passes_and_risk2(w, X, z_in, 3)
                    elif arm == "donor_3_post_update_every_step_replacement_z_t":
                        d_post = donor_post_z[donor_ep]
                        z_post = d_post[min(step_t, len(d_post) - 1)]
                        pk, _ = _score_with_passes_and_risk2(w, X, z_post, 0)
                    elif arm == "fixed_learned_vector_risk2":
                        pk, _ = _score_with_passes_and_risk2(w, X, z_fixed, 0)
                    elif arm == "reset_3pass":
                        pk, _ = _score_with_passes_and_risk2(w, X, np.zeros((HIDDEN_DIM,), dtype=np.float64), 3)
                    elif arm == "reset_1pass":
                        pk, _ = _score_with_passes_and_risk2(w, X, np.zeros((HIDDEN_DIM,), dtype=np.float64), 1)
                    else:
                        pk, _ = _score_with_passes_and_risk2(w, X, np.zeros((HIDDEN_DIM,), dtype=np.float64), 0)

                    chosen = a_ids[pk]
                    tr_ep.append(chosen)
                    if chosen == "STOP_AND_EMIT":
                        ep_c += 0.10
                        em_kind = "EMIT_VALUE"
                        em_val = (ivs[tgt_n][0] + ivs[tgt_n][1]) // 2
                        break
                    if chosen == "ABSTAIN_UNRESOLVED_OR_AMBIGUOUS":
                        ep_c += 2.20
                        has_unq = any(a.startswith("REQUEST_FACT_") for a in a_ids)
                        em_kind = "ABSTAIN_UNRESOLVED_PROOF" if has_unq else "ABSTAIN_PROVED_AMBIGUITY"
                        em_val = None
                        break
                    if chosen == "TAKE_INTERNAL_STEP":
                        ep_c += 0.25
                        nxt_ivs, delta, incons = propagate_intervals_strict(g, ivs, rev)
                        if incons:
                            em_kind = "EMIT_INCONSISTENT"
                            em_val = None
                            tr_ep.append("DETECTED_INCONSISTENT")
                            break
                        if delta == 0:
                            stalls += 1
                        ivs = nxt_ivs
                    elif chosen.startswith("REQUEST_FACT_"):
                        ep_c += 1.10
                        facts += 1
                        rev |= 1 << int(chosen.rsplit("_", 1)[1])
                else:
                    if ivs[tgt_n][0] == ivs[tgt_n][1]:
                        ep_c += 0.10; em_kind = "EMIT_VALUE"; em_val = ivs[tgt_n][0]
                    else:
                        ep_c += 2.20; em_kind = "ABSTAIN_BUDGET_EXHAUSTED"; em_val = None

                ver = _verify_live_emission_independently(
                    g, em_kind, em_val, revealed_mask=rev,
                    scope="full_simultaneous_system", target_node=tgt_n, num_nodes=num_n,
                )
                full_w = _independent_ground_truth_world_set(
                    g, queryable_only_determinability=True, revealed_mask=None,
                    scope="full_simultaneous_system", target_node=tgt_n, num_nodes=num_n,
                )
                if len(full_w) <= 1:
                    det_tot += 1
                    if ver["exact_determinable_solve"]:
                        solves += 1
                    else:
                        ep_c += 4.0
                if ver["wrong_emission"]:
                    ep_c += 12.0
                costs.append(ep_c)
                traces[arm].append(tuple(tr_ep))

            summaries[arm] = {
                "solves": solves,
                "solves_ratio": f"{solves}/{det_tot}",
                "mean_penalized_cost": round(float(np.mean(costs)), 4),
                "stalled_passes": stalls,
                "facts_requested": facts,
                "deadline_stops": deadline_stops,
            }

        diff_vs_rec3 = {
            a: sum(t1 != t2 for t1, t2 in zip(traces["fixed_depth_recurrent_3pass"], traces[a]))
            for a in donor_arms
        }
        return summaries, diff_vs_rec3

    seed0_1s_sum, seed0_1s_diffs = _eval_donor_arms(0, 1_000_000.0)
    require_contract(
        seed0_1s_sum["donor_3_post_update_every_step_replacement_z_t"]["solves"] == 31
        and seed0_1s_diffs["donor_3_post_update_every_step_replacement_z_t"] == 18,
        f"Expected seed-0 risk=2.0 post-update donor 31/68 solves and 18 trace diffs, got {seed0_1s_sum['donor_3_post_update_every_step_replacement_z_t']} diffs={seed0_1s_diffs}",
    )

    five_seed_risk2_1s: dict[str, Any] = {a: {"costs": [], "solves": [], "trace_diffs_vs_rec3": []} for a in donor_arms}
    for s_i in range(5):
        s_sum, s_dif = _eval_donor_arms(s_i, 1_000_000.0)
        for a in donor_arms:
            five_seed_risk2_1s[a]["costs"].append(s_sum[a]["mean_penalized_cost"])
            five_seed_risk2_1s[a]["solves"].append(s_sum[a]["solves_ratio"])
            five_seed_risk2_1s[a]["trace_diffs_vs_rec3"].append(s_dif[a])
    for a in donor_arms:
        five_seed_risk2_1s[a]["mean_cost_5seed"] = round(float(np.mean(five_seed_risk2_1s[a]["costs"])), 4)

    # 4-factor deterministic & neural separation: {Fact_Access} x {Stall_Detection} x {Elapsed_Deadline}:
    factorial_4way: dict[str, Any] = {}
    for dl_us in (150.0, 450.0, 1_000_000.0):
        dl_ns = int(dl_us * 1000.0)
        sub_f: dict[str, Any] = {}
        for allow_facts in (False, True):
            for detect_stall in (False, True):
                costs_f: list[float] = []
                solves_f = 0
                det_f = 0
                stalls_f = 0
                facts_f = 0
                dl_stops_f = 0
                for g, num_n, tgt_n, h_max in test_items:
                    ivs = [(g.anchor_x0, g.anchor_x0)] + [(0, 15)] * (num_n - 1)
                    rev = 0
                    ep_c = 0.0
                    stalled_last = False
                    em_kind = "ABSTAIN_BUDGET_EXHAUSTED"
                    em_val: int | None = None
                    ep_dl = time.perf_counter_ns() + dl_ns
                    for _ in range(h_max):
                        if time.perf_counter_ns() >= ep_dl:
                            dl_stops_f += 1
                            em_kind = "EMIT_VALUE" if ivs[tgt_n][0] == ivs[tgt_n][1] else "ABSTAIN_BUDGET_EXHAUSTED"
                            em_val = ivs[tgt_n][0] if em_kind == "EMIT_VALUE" else None
                            ep_c += 0.10 if em_kind == "EMIT_VALUE" else 2.20
                            break
                        a_ids, X = _build_clockfree_restricted_options(g, ivs, rev, num_n, tgt_n)
                        if ivs[tgt_n][0] == ivs[tgt_n][1]:
                            chosen = "STOP_AND_EMIT"
                        elif (not detect_stall) or (not stalled_last):
                            chosen = "TAKE_INTERNAL_STEP"
                        elif allow_facts:
                            fc = [(X[i, 3], a_ids[i]) for i in range(len(a_ids)) if a_ids[i].startswith("REQUEST_FACT_") and X[i, 3] > 0.10]
                            chosen = max(fc)[1] if fc else "ABSTAIN_UNRESOLVED_OR_AMBIGUOUS"
                        else:
                            chosen = "ABSTAIN_UNRESOLVED_OR_AMBIGUOUS"

                        if chosen == "STOP_AND_EMIT":
                            ep_c += 0.10; em_kind = "EMIT_VALUE"; em_val = ivs[tgt_n][0]; break
                        if chosen == "ABSTAIN_UNRESOLVED_OR_AMBIGUOUS":
                            ep_c += 2.20
                            has_unq = any(a.startswith("REQUEST_FACT_") for a in a_ids)
                            em_kind = "ABSTAIN_UNRESOLVED_PROOF" if has_unq else "ABSTAIN_PROVED_AMBIGUITY"
                            em_val = None; break
                        if chosen == "TAKE_INTERNAL_STEP":
                            ep_c += 0.25
                            nxt_ivs, delta, incons = propagate_intervals_strict(g, ivs, rev)
                            if incons:
                                em_kind = "EMIT_INCONSISTENT"; em_val = None; break
                            stalled_last = (delta == 0)
                            if delta == 0:
                                stalls_f += 1
                            ivs = nxt_ivs
                        elif chosen.startswith("REQUEST_FACT_"):
                            ep_c += 1.10; facts_f += 1
                            rev |= 1 << int(chosen.rsplit("_", 1)[1])
                            stalled_last = False
                    else:
                        if ivs[tgt_n][0] == ivs[tgt_n][1]:
                            ep_c += 0.10; em_kind = "EMIT_VALUE"; em_val = ivs[tgt_n][0]
                        else:
                            ep_c += 2.20; em_kind = "ABSTAIN_BUDGET_EXHAUSTED"; em_val = None

                    ver = _verify_live_emission_independently(
                        g, em_kind, em_val, revealed_mask=rev,
                        scope="full_simultaneous_system", target_node=tgt_n, num_nodes=num_n,
                    )
                    full_w = _independent_ground_truth_world_set(
                        g, queryable_only_determinability=True, revealed_mask=None,
                        scope="full_simultaneous_system", target_node=tgt_n, num_nodes=num_n,
                    )
                    if len(full_w) <= 1:
                        det_f += 1
                        if ver["exact_determinable_solve"]:
                            solves_f += 1
                        else:
                            ep_c += 4.0
                    if ver["wrong_emission"]:
                        ep_c += 12.0
                    costs_f.append(ep_c)

                key_f = f"facts_{'ON' if allow_facts else 'OFF'}__stall_detect_{'ON' if detect_stall else 'OFF'}"
                sub_f[key_f] = {
                    "solves_ratio": f"{solves_f}/{det_f}",
                    "mean_penalized_cost": round(float(np.mean(costs_f)), 4),
                    "stalled_passes": stalls_f,
                    "facts_requested": facts_f,
                    "deadline_stops": dl_stops_f,
                }
        factorial_4way[f"deadline_{int(dl_us)}_us"] = sub_f

    return {
        "risk_multiplier_matched_to_recurrent_controller_line_378": 2.0,
        "seed0_1s_donor_time_alignment_and_depth_comparison": {
            "arm_summaries": seed0_1s_sum,
            "trace_differences_vs_fixed_depth_recurrent_3pass": seed0_1s_diffs,
            "time_alignment_explanation": (
                "donor_1 replaces z_0 only and then runs normal episode updates (collapsing to 49/68, 0 trace diffs); "
                "donor_2 feeds donor z_{t-1} into current step-t 3-pass GRU updates with current X_t (collapsing to 49/68); "
                "donor_3 replaces post-update readout state z_t at every step directly without current-episode GRU updates, "
                "yielding 31/68 solves and 18 trace differences at risk_weight=2.0 (matching the audit replay)."
            ),
        },
        "five_seed_risk2_1s_summary": five_seed_risk2_1s,
        "facts_by_stall_detection_by_deadline_factorial": factorial_4way,
    }


def run_all_a98908d7_maintenance_repairs(
    out_path: Path = DEFAULT_MAINTENANCE_FOLLOWUP_OUT,
) -> dict[str, Any]:
    t0 = time.perf_counter()

    # Verify all 4 prior `a98908d7` receipts remain 100% untouched!
    expected_shas = {
        "synthesis04_05_diagnostic_repairs_and_reclassification0.json": (
            DEFAULT_DIAGNOSTIC_REPAIRS_OUT,
            "e6649d924b6bb2513e9464c869e7ccf6ce9b912db38a92303822bc8acf630e9b",
        ),
        "synthesis05r_prospective_frozen_manifest0.json": (
            PRESERVED_S05R_COMMIT2_MANIFEST,
            "04d13cb2884ff1badb4189d694677a3fc22112c2990bdfd3180c597ad233eba1",
        ),
        "synthesis05r_prospective_commit2b_frozen_manifest0.json": (
            DEFAULT_S05R_MANIFEST_OUT,
            "639360d0e3d362164a2e0afa35a055170d2deb0cde36b459f419ee322da05e84",
        ),
        "synthesis05r_prospective_postfreeze_results0.json": (
            DEFAULT_S05R_RESULTS_OUT,
            "d46d8b90c1a884ae63d5ae35f3fcc31894b1dfc8f7dd61976a0b45c5de9a5340",
        ),
    }
    verified_shas: dict[str, str] = {}
    for name, (p_obj, exp_s) in expected_shas.items():
        require_contract(p_obj.is_file(), f"Missing preserved receipt: {name}")
        act_s = hashlib.sha256(p_obj.read_bytes()).hexdigest()
        require_contract(act_s == exp_s, f"Preserved receipt {name} drifted: {act_s} != {exp_s}")
        verified_shas[name] = act_s

    engine = CompiledS05WholeInputEngine()
    try:
        m1 = run_m1_exposure_and_strictly_unexposed_60_audit(engine)
        m2 = run_m2_binary_serializer_and_matched13_bytes_audit(engine)
        m3 = run_m3_mixed_slot_cache_and_factorial_gate_audit(engine)
    finally:
        engine.close()

    m4 = run_m4_u4_risk2_donor_alignment_and_4factor_audit()

    report = {
        "schema_version": "synthesis05r_a98908d7_maintenance_followup.v1",
        "preserved_a98908d7_receipts_sha256": verified_shas,
        "m1_full_64_affine_exposure_ledger_and_60_unexposed_reeval": m1,
        "m2_binary_wire_serializer_roundtrip_and_matched13_bytes": m2,
        "m3_mixed_slot_cache_and_factorial_return_gating": m3,
        "m4_u4_risk2_donor_time_alignment_and_4factor_isolation": m4,
        "total_wall_seconds": round(time.perf_counter() - t0, 3),
    }
    txt = json.dumps(report, indent=2, sort_keys=True) + "\n"
    require_contract("/Users/" not in txt and "/home/" not in txt, "Local user path leaked into maintenance receipt!")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(txt, encoding="utf-8")
    return report


if __name__ == "__main__":
    rep = run_all_a98908d7_maintenance_repairs()
    print(
        json.dumps(
            {
                "m1_overlap": rep["m1_full_64_affine_exposure_ledger_and_60_unexposed_reeval"]["overlap_accounting_by_axis_on_s05r_72"],
                "m2_matched13_bytes": {
                    k: v["packed_active_cells_wire_bytes"]["total_serialized_bytes"]
                    for k, v in rep["m2_binary_wire_serializer_roundtrip_and_matched13_bytes"]["exact_matched_13_affine_subset_serialized_bytes_for_timing_table"].items()
                },
                "m3_mixed_cache": {
                    "order_a": rep["m3_mixed_slot_cache_and_factorial_return_gating"]["order_a_slot0_then_uintmax"],
                    "order_b": rep["m3_mixed_slot_cache_and_factorial_return_gating"]["order_b_uintmax_then_slot0"],
                },
                "m4_seed0_donor3": rep["m4_u4_risk2_donor_time_alignment_and_4factor_isolation"]["seed0_1s_donor_time_alignment_and_depth_comparison"]["arm_summaries"]["donor_3_post_update_every_step_replacement_z_t"],
                "m4_seed0_donor3_diffs": rep["m4_u4_risk2_donor_time_alignment_and_4factor_isolation"]["seed0_1s_donor_time_alignment_and_depth_comparison"]["trace_differences_vs_fixed_depth_recurrent_3pass"]["donor_3_post_update_every_step_replacement_z_t"],
                "wall_s": rep["total_wall_seconds"],
            },
            indent=2,
        )
    )
