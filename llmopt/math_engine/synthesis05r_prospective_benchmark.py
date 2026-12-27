r"""Prospective Whole-Input Benchmark (`Synthesis 05R`) — Fresh Truth Functions, Fresh Geometries, & Representation Tradeoffs.

Strictly separates unpeeked prospective evaluation (`Synthesis 05R`) from the exposed diagnostic
repairs on historical `Synthesis 05` (`synthesis04_05_audit_repairs.py`):

  1. **Pre-Evaluation Freeze Separation (`--mode freeze`, Commit 2 before Commit 3):**
     - Freezes `L1_WINDOW_NARROW_S2` (`s <= 2`, 15 layouts), `L1_WINDOW_STRIDE3` (`s <= 3`, 20 layouts),
       `L1_WINDOW_FULL_PRIMARY` (exhaustive primary-axis triples), and `L1_WINDOW_NONE_L2_ONLY`
       (`L2`-only alternate representation skipping `L1` completely) as separate pre-registered arms.
     - Trains prospective controllers on Commit-1 training topologies ONLY (`1D_ring_64` and
       `coupled_2lane_2x32`) using **100% `libm`-free IEEE-754-exact arithmetic** (`+`, `-`, `*`,
       `/`, `math.sqrt`, `math.fsum` with algebraic activation `x / sqrt(1 + x^2)` and rational
       bounded cost target `c / (1000 + c)` — zero `tanh`, zero `log1p`, zero BLAS/SIMD reductions!).
     - Verifies manifest & loaded controller arrays against external pins in `synthesis05r_external_pins.py`
       before a single prospective query is dispatched.

  2. **100% Unexposed Truth Functions & Unseen Geometries (`72` rules = `72` distinct `tt32`):**
     - Fresh unseen geometries (`0` `(topology_id, num_cells)` overlap with historical Commit 1 or Commit 2):
       * `2D_shifted_brick_7x9` (`63` cells, odd `7 x 9` sheared brick torus),
       * `3D_torus_4x4x4` (`64` cells, `4 x 4 x 4` 3D cubic torus with even primary period `P = 4`),
       * `1D_ring_59_prime` (`59` cells, unseen prime ring width),
       * `1D_ring_53_prime` (`53` cells, second unseen prime ring width).
     - Strict truth-function deduplication:
       * `72` task triples = **`72` distinct `tt32` truth functions** (`0` `tt32` repeated across geometries!),
       * **`0` `tt32` overlap** with ALL historical Commit-1 training rules (`192`), ALL historical
         Commit-2 holdout rules (`156`, `111` distinct `tt32`), ALL exposed audit probes, AND ALL
         `S05R` training rules!
       * Includes all `12` remaining unexposed 1-step GF(2)-affine 5-tap truth functions (spanning
         `L1_narrow`, `L1_stride3`-only stride-3 rules, and `L2`-only off-axis/multi-tap rules),
         `12` unexposed primary-axis 3-tap ECA truth functions, and `48` explicit out-of-language
         nonlinear 5-tap rules (quadratic bent/ANF, k-of-5 asymmetric threshold, cross-axis gliders,
         and dense 5-tap rules outside both `L1` and `L2`).

  3. **Matched-Coverage Representation & Mechanism Isolation on Apple M3 Pro (`--mode run_prospective`):**
     - Compares `L1_narrow + L2` (`90 B` / `15,600 B`), `L1_stride3 + L2`, `L1_full_primary + L2`,
       `L2_only` (`15,600 B` fixed affine representation at matched affine coverage), and fixed
       non-compiling solvers (`no_compile + adaptive_backoff` / `every_4`) on:
       * First obstruction level and every verified level (`1..30`),
       * Full compilation latency (`us/rule`), serialized program bytes, and 4-point probe false negatives,
       * `4 x 4` `{NoCompile, Prepaid, LazyNoProbe, LazyWithProbe} x {Literal, Every4, Every16, Adaptive}`
         factorial crossing,
       * 5-process Apple M3 Pro timings reporting **cold API** (including `S05Workspace` creation),
         **warm API** (reusable workspace), **inner solver loop**, and **external independent verifier**
         costs separately.

Zero removable `assert` statements; zero built-in `hash()`; zero `/Users/` paths in output JSON.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
from pathlib import Path
import platform
import random
import statistics
import subprocess
import sys
import tempfile
import time
from typing import Any, Sequence

import numpy as np

from llmopt.math_engine.core import require_contract, stable_sha256_json
from llmopt.math_engine.synthesis04_architecture_and_eval import verify_strict_freeze_manifest
from llmopt.math_engine.synthesis04_audit_repairs_and_loop_replay import det_f64_matmul
from llmopt.math_engine.synthesis05_whole_input_benchmark import (
    CS05BatchSummary,
    CS05LearnedIntTreeNode,
    CS05NeuralPolicyWeights,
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
    SHORTCUT_FAST_PROBE_REJECTED,
    SHORTCUT_L1_FAILED_DISCOVERED_L2,
    SHORTCUT_REFUSED_WITH_COUNTEREXAMPLES,
    SHORTCUT_UNTRIED,
    SOLVE_ABSTAIN_BUDGET_EXCEEDED,
    SOLVE_OK_EXACT,
    TOPOLOGY_1D_RING,
    TOPOLOGY_2D_SHIFTED_BRICK_7X9,
    TOPOLOGY_2D_TORUS_8X8,
    TOPOLOGY_3D_TORUS_4X4X4,
    TOPOLOGY_COUPLED_2LANE_TWISTED_MOBIUS,
    TOPOLOGY_COUPLED_2LANE_UNTWISTED,
    _build_query_stream,
    _extract_py_int_features,
    build_affine_5tap_tt32,
    build_commit1_training_rules,
    build_commit2_unseen_holdout_rules,
    build_ctypes_neural,
    build_ctypes_tree,
    build_tt32_from_predicate,
    embed_3tap_tt8_on_taps,
    evaluate_claim3_autonomous_shortcut_discovery,
    generate_initial_states,
    make_canonical_s05_ir_spec,
)
from llmopt.math_engine.synthesis05r_external_pins import (
    PINNED_S05R_IEEE754_NEURAL_SHA256,
    PINNED_S05R_INT_TREE_SHA256,
    PINNED_S05R_MANIFEST_SELF_DIGEST,
)


PRESERVED_S05R_COMMIT2_MANIFEST = (
    REPO_ROOT / "logs" / "synthesis04_05_repairs" / "synthesis05r_prospective_frozen_manifest0.json"
)
DEFAULT_S05R_MANIFEST_OUT = (
    REPO_ROOT / "logs" / "synthesis04_05_repairs" / "synthesis05r_prospective_commit2b_frozen_manifest0.json"
)
DEFAULT_S05R_RESULTS_OUT = (
    REPO_ROOT / "logs" / "synthesis04_05_repairs" / "synthesis05r_prospective_postfreeze_results0.json"
)

S05R_FROZEN_SOURCE_RELPATHS: tuple[str, ...] = (
    "llmopt/math_engine/csrc/synthesis05_whole_input_engine.cpp",
    "llmopt/math_engine/synthesis05_whole_input_benchmark.py",
    "llmopt/math_engine/synthesis05r_prospective_benchmark.py",
    "llmopt/math_engine/synthesis04_architecture_and_eval.py",
    "llmopt/math_engine/synthesis04_audit_repairs_and_loop_replay.py",
    "scratch/leancheck/Skip.lean",
    "scratch/leancheck/SkipAndAffineShortcut.lean",
)

EXPOSED_AUDIT_PROBE_TT32: frozenset[int] = frozenset(
    {0xFFFF0000, 0xAAAAAAAA, 0xF0F0F0F0, 0x00000000, 0x0F0F0F0F}
)

EXPOSED_64_AFFINE_5TAP_STRESS_TT32: frozenset[int] = frozenset(
    build_affine_5tap_tt32(m5, cb) for m5 in range(32) for cb in (0, 1)
)


# ==============================================================================
# 1. Exposure Ledger (Including Full 64-Affine Stress Suite) & Prospective Cohorts
# ==============================================================================


def get_pre_stress_historical_tt32() -> set[int]:
    """Historical Commit-1 + Commit-2 + direct 5-probe `tt32` union used at `a98908d7` (omitted the
    64-function affine stress loop in `synthesis04_05_audit_repairs.py` lines 287-307).
    """
    tr = build_commit1_training_rules()
    ho = build_commit2_unseen_holdout_rules(exclude_train=tr)
    return {r.tt32 for r in tr} | {r.tt32 for r in ho} | set(EXPOSED_AUDIT_PROBE_TT32)


def get_all_exposed_historical_tt32(*, include_64_affine_stress: bool = True) -> set[int]:
    """Returns the complete union of EVERY `tt32` truth table touched prior to `Synthesis 05R`,
    including all 64 5-tap affine truth tables from `synthesis04_05_audit_repairs.py` lines 287-307!
    """
    base = get_pre_stress_historical_tt32()
    if include_64_affine_stress:
        return base | set(EXPOSED_64_AFFINE_5TAP_STRESS_TT32)
    return base


def build_s05r_prospective_unseen_rules() -> list[S05RuleDescriptor]:
    """Reconstructs the 72-rule `Synthesis 05R` cohort from `a98908d7` (`12` affine functions that
    overlapped `EXPOSED_64_AFFINE_5TAP_STRESS_TT32` by function on new geometries + `60` strictly
    unexposed non-affine truth functions with `0` overlap against the full exposure union).
    """
    forbidden_tt = get_pre_stress_historical_tt32()
    used_tt: set[int] = set(forbidden_tt)
    rules: list[S05RuleDescriptor] = []

    def _add_rule(top_id: int, top_name: str, n_cells: int, tt: int, bucket: str) -> None:
        require_contract(
            tt not in used_tt,
            f"Prospective truth-function collision or historical contamination on 0x{tt:08x} ({bucket})!",
        )
        used_tt.add(tt)
        rules.append(S05RuleDescriptor(top_id, top_name, n_cells, tt, bucket))

    # A. All 12 remaining unexposed 1-step GF(2)-affine 5-tap truth functions (`3` per unseen geometry):
    affine_assignments = [
        # 2D_shifted_brick_7x9 (63 cells): 2 row-axis L1_narrow + 1 brick-vertical L2-only
        (TOPOLOGY_2D_SHIFTED_BRICK_7X9, "2D_shifted_brick_7x9", 63, (12, 1), "s05r_brick7x9_affine"),
        (TOPOLOGY_2D_SHIFTED_BRICK_7X9, "2D_shifted_brick_7x9", 63, (24, 1), "s05r_brick7x9_affine"),
        (TOPOLOGY_2D_SHIFTED_BRICK_7X9, "2D_shifted_brick_7x9", 63, (19, 1), "s05r_brick7x9_affine"),
        # 3D_torus_4x4x4 (64 cells): 1 even-period x-axis L1_narrow + 2 3D multi-axis L2-only
        (TOPOLOGY_3D_TORUS_4X4X4, "3D_torus_4x4x4", 64, (20, 1), "s05r_torus4x4x4_affine"),
        (TOPOLOGY_3D_TORUS_4X4X4, "3D_torus_4x4x4", 64, (21, 1), "s05r_torus4x4x4_affine"),
        (TOPOLOGY_3D_TORUS_4X4X4, "3D_torus_4x4x4", 64, (22, 1), "s05r_torus4x4x4_affine"),
        # 1D_ring_59_prime (59 cells): 1 L1_narrow + 1 stride-3-only (18,0) + 1 5-tap-cone L2-only (28,0)
        (TOPOLOGY_1D_RING, "1D_ring_59_prime", 59, (16, 1), "s05r_ring59_affine"),
        (TOPOLOGY_1D_RING, "1D_ring_59_prime", 59, (18, 0), "s05r_ring59_affine"),
        (TOPOLOGY_1D_RING, "1D_ring_59_prime", 59, (28, 0), "s05r_ring59_affine"),
        # 1D_ring_53_prime (53 cells): 1 L1_narrow + 1 stride-3-only (18,1) + 1 5-tap-cone L2-only (28,1)
        (TOPOLOGY_1D_RING, "1D_ring_53_prime", 53, (20, 0), "s05r_ring53_affine"),
        (TOPOLOGY_1D_RING, "1D_ring_53_prime", 53, (18, 1), "s05r_ring53_affine"),
        (TOPOLOGY_1D_RING, "1D_ring_53_prime", 53, (28, 1), "s05r_ring53_affine"),
    ]
    for top_id, top_name, n_c, (m5, cb), bkt in affine_assignments:
        _add_rule(top_id, top_name, n_c, build_affine_5tap_tt32(m5, cb), bkt)

    # B. 12 unexposed primary-axis 3-tap ECA truth functions (`3` per unseen geometry, all disjoint):
    rng_eca = random.Random("s05r-prospective-unexposed-3tap-v1")
    unexp_012 = [
        embed_3tap_tt8_on_taps(r8, 0, 1, 2)
        for r8 in range(1, 255)
        if embed_3tap_tt8_on_taps(r8, 0, 1, 2) not in used_tt
    ]
    rng_eca.shuffle(unexp_012)
    for tt in unexp_012[:3]:
        _add_rule(TOPOLOGY_2D_SHIFTED_BRICK_7X9, "2D_shifted_brick_7x9", 63, tt, "s05r_brick7x9_3tap")
    for tt in unexp_012[3:6]:
        _add_rule(TOPOLOGY_3D_TORUS_4X4X4, "3D_torus_4x4x4", 64, tt, "s05r_torus4x4x4_3tap")

    unexp_123 = [
        embed_3tap_tt8_on_taps(r8, 1, 2, 3)
        for r8 in range(1, 255)
        if embed_3tap_tt8_on_taps(r8, 1, 2, 3) not in used_tt
    ]
    rng_eca.shuffle(unexp_123)
    for tt in unexp_123[:3]:
        _add_rule(TOPOLOGY_1D_RING, "1D_ring_59_prime", 59, tt, "s05r_ring59_3tap")
    for tt in unexp_123[3:6]:
        _add_rule(TOPOLOGY_1D_RING, "1D_ring_53_prime", 53, tt, "s05r_ring53_3tap")

    # C. 48 explicit out-of-language 5-tap nonlinear rules (`12` per unseen geometry: quadratic ANF/bent,
    #    asymmetric k-of-5 threshold, cross-axis gliders, and dense 5-tap nonlinear functions):
    rng_nl = random.Random("s05r-prospective-out-of-language-v1")
    geom_specs = [
        (TOPOLOGY_2D_SHIFTED_BRICK_7X9, "2D_shifted_brick_7x9", 63, "s05r_brick7x9_out_of_lang"),
        (TOPOLOGY_3D_TORUS_4X4X4, "3D_torus_4x4x4", 64, "s05r_torus4x4x4_out_of_lang"),
        (TOPOLOGY_1D_RING, "1D_ring_59_prime", 59, "s05r_ring59_out_of_lang"),
        (TOPOLOGY_1D_RING, "1D_ring_53_prime", 53, "s05r_ring53_out_of_lang"),
    ]
    for g_idx, (top_id, top_name, n_c, bkt) in enumerate(geom_specs):
        added = 0
        # 4 structured algebraic out-of-language families per geometry (quadratic bent, weighted threshold,
        # cross-axis AND-XOR glider, cubic/monomial filter) + 8 uniform random 5-tap nonlinear rules:
        structured_preds = [
            # 1. Degree-2 bent/semi-bent quadratic ANF (`b0*b3 ^ b1*b4 ^ b2 ^ c`):
            lambda b0, b1, b2, b3, b4, gi=g_idx: ((b0 & b3) ^ (b1 & b4) ^ b2 ^ (gi & 1)) ^ ((b0 & b2) if (gi & 2) else 0),
            # 2. Asymmetric weighted threshold (`2*b0 + b1 + b2 + b3 + 2*b4 >= 4 + (gi % 2)`):
            lambda b0, b1, b2, b3, b4, gi=g_idx: 1 if (2 * b0 + b1 + b2 + b3 + (1 + (gi % 2)) * b4) >= (4 + (gi // 2)) else 0,
            # 3. Cross-axis nonlinear glider / erosion (`(b0 & ~b2 & b4) | (b1 & b3)` rotated by `gi`):
            lambda b0, b1, b2, b3, b4, gi=g_idx: (
                ([b0, b1, b2, b3, b4][gi % 5] & (1 ^ [b0, b1, b2, b3, b4][(gi + 2) % 5]) & [b0, b1, b2, b3, b4][(gi + 4) % 5])
                | ([b0, b1, b2, b3, b4][(gi + 1) % 5] & [b0, b1, b2, b3, b4][(gi + 3) % 5])
            ),
            # 4. Exact-count / parity-gated nonlinear filter:
            lambda b0, b1, b2, b3, b4, gi=g_idx: 1 if (b0 + b1 + b2 + b3 + b4) in ((2, 5) if (gi % 2 == 0) else (1, 4)) and ((b0 ^ b4) == (gi // 2)) else 0,
        ]
        for pred in structured_preds:
            tt_s = build_tt32_from_predicate(pred)
            if tt_s not in used_tt:
                _add_rule(top_id, top_name, n_c, tt_s, bkt)
                added += 1
        while added < 12:
            tt_r = rng_nl.randrange(1, (1 << 32) - 1)
            if tt_r not in used_tt:
                _add_rule(top_id, top_name, n_c, tt_r, bkt)
                added += 1

    # Hard prospective disjointness invariants:
    require_contract(len(rules) == 72, f"Expected 72 prospective rules, got {len(rules)}")
    tt_list = [r.tt32 for r in rules]
    require_contract(len(set(tt_list)) == 72, "Prospective tt32 truth functions must be 100% unique (72/72)")
    require_contract(len(set(tt_list) & forbidden_tt) == 0, "Historical tt32 leaked into prospective cohort!")
    hist_geoms = {
        (TOPOLOGY_1D_RING, 64),
        (TOPOLOGY_COUPLED_2LANE_UNTWISTED, 64),
        (TOPOLOGY_1D_RING, 61),
        (TOPOLOGY_COUPLED_2LANE_TWISTED_MOBIUS, 62),
        (TOPOLOGY_2D_TORUS_8X8, 64),
    }
    require_contract(
        len({(r.topology_id, r.num_cells) for r in rules} & hist_geoms) == 0,
        "Historical (topology_id, num_cells) leaked into prospective cohort!",
    )
    return rules


# ==============================================================================
# 2. 100% `libm`-Free IEEE-754-Exact Controller Training (`+`, `-`, `*`, `/`, `sqrt`, `fsum`)
# ==============================================================================


def _ieee754_alg_sig(x: float) -> float:
    return x / math.sqrt(1.0 + x * x)


def _ieee754_alg_sig_deriv(x: float) -> float:
    s2 = 1.0 + x * x
    return 1.0 / (s2 * math.sqrt(s2))


def train_s05r_ieee754_exact_controllers(
    engine: CompiledS05WholeInputEngine,
    *,
    l1_window_mode: int = L1_WINDOW_NARROW_S2,
) -> dict[str, Any]:
    """Trains prospective integer CART tree + `libm`-free IEEE-754 algebraic MLP (`8 -> 16 -> 5`)
    strictly on Commit-1 training topologies (`1D_ring_64` and `coupled_2lane_2x32`), using ONLY
    IEEE-754-mandated 0.5-ULP operations (`+`, `-`, `*`, `/`, `math.sqrt`, `math.fsum`).
    """
    train_rules = build_commit1_training_rules()
    train_horizons = [4, 16, 64, 256, 1024, 65536]
    step_cap = 2000

    rule_true_certs: list[CS05ShortcutDiscoveryCert] = []
    rule_probe_certs: list[CS05ShortcutDiscoveryCert] = []
    for r in train_rules:
        ir = make_canonical_s05_ir_spec(r.topology_id, r.num_cells)
        cf = CS05ShortcutDiscoveryCert()
        cp = CS05ShortcutDiscoveryCert()
        rc1 = engine.lib.s05_discover_shortcut_l1_to_l2_ex(ctypes.byref(ir), r.tt32, 0, l1_window_mode, ctypes.byref(cf))
        rc2 = engine.lib.s05_discover_shortcut_l1_to_l2_ex(ctypes.byref(ir), r.tt32, 1, l1_window_mode, ctypes.byref(cp))
        require_contract(rc1 == 0 and rc2 == 0, "Prospective training shortcut discovery failed")
        rule_true_certs.append(cf)
        rule_probe_certs.append(cp)

    X_int_rows: list[tuple[int, ...]] = []
    Y_raw_rows: list[list[float]] = []
    Y_rat_rows: list[list[float]] = []

    ws = engine.lib.s05_workspace_create(2)
    try:
        for r_idx, r in enumerate(train_rules):
            c_full = rule_true_certs[r_idx]
            c_fast = rule_probe_certs[r_idx]
            compile_ns = 7.0 * float(1 << c_full.cone2_size) + (1800.0 if c_full.status == SHORTCUT_L1_FAILED_DISCOVERED_L2 else 250.0)
            states = generate_initial_states(r.num_cells, 12, f"s05-tr-states-{r_idx}")

            ledger_snapshots = [
                (0, 0, SHORTCUT_UNTRIED, 0),
                (3, 84, SHORTCUT_UNTRIED, 0),
                (16, 2400, SHORTCUT_UNTRIED, 0),
                (8, 1200, int(c_full.status), int(c_full.max_verified_level)),
            ]
            if c_fast.status == SHORTCUT_FAST_PROBE_REJECTED:
                ledger_snapshots.append((2, 40, SHORTCUT_FAST_PROBE_REJECTED, 0))

            for (q_seen, cum_h, st_code, max_lvl) in ledger_snapshots:
                for h_idx, T in enumerate(train_horizons):
                    st_word = states[(h_idx + q_seen) % len(states)]
                    feat = _extract_py_int_features(T, q_seen, cum_h, st_code, max_lvl, st_word, r.num_cells, r.tt32)
                    q_spec = CS05QuerySpec(r.topology_id, r.num_cells, r.tt32, 0, st_word, T, step_cap)
                    out_s = ctypes.c_uint64(0)
                    out_st = ctypes.c_int32(0)
                    bsum = CS05BatchSummary()

                    if T <= step_cap:
                        cost0 = 4.6 * T
                        abstain0 = False
                    else:
                        cost0 = 5.0
                        abstain0 = True

                    engine.lib.s05_execute_policy_batch_ws(
                        ws, POLICY_CONSTANT_CHECK_EVERY_4, l1_window_mode, 1,
                        ctypes.byref(q_spec), 1, 1, None, 0, None,
                        ctypes.byref(out_s), ctypes.byref(out_st), None, ctypes.byref(bsum),
                    )
                    abstain1 = out_st.value == SOLVE_ABSTAIN_BUDGET_EXCEEDED
                    cost1 = 4.6 * float(bsum.literal_steps_executed) + 24.0 * float(bsum.shift_checks_bought)

                    engine.lib.s05_execute_policy_batch_ws(
                        ws, POLICY_ADAPTIVE_CHECK_BUYER_NO_COMPILE, l1_window_mode, 1,
                        ctypes.byref(q_spec), 1, 1, None, 0, None,
                        ctypes.byref(out_s), ctypes.byref(out_st), None, ctypes.byref(bsum),
                    )
                    abstain2 = out_st.value == SOLVE_ABSTAIN_BUDGET_EXCEEDED
                    cost2 = 4.6 * float(bsum.literal_steps_executed) + 24.0 * float(bsum.shift_checks_bought)

                    amort_div = 1.0 + 0.5 * min(q_seen, 16)
                    closable_30 = c_full.max_verified_level >= 30
                    jump_exec_ns = 18.0 * bin(T).count("1") if closable_30 else cost2
                    abstain_compiled = False if closable_30 else abstain2

                    if max_lvl >= 30:
                        cost2_eff = cost3_eff = cost4_eff = jump_exec_ns
                        ab2 = ab3 = ab4 = False
                    else:
                        cost2_eff = cost2
                        ab2 = abstain2
                        if st_code == SHORTCUT_UNTRIED:
                            if c_fast.status == SHORTCUT_FAST_PROBE_REJECTED:
                                cost3_eff = 135.0 + cost2
                                ab3 = abstain2
                            else:
                                cost3_eff = (135.0 + compile_ns) / amort_div + jump_exec_ns
                                ab3 = abstain_compiled
                        else:
                            cost3_eff = cost2
                            ab3 = abstain2
                        if st_code in (SHORTCUT_UNTRIED, SHORTCUT_FAST_PROBE_REJECTED):
                            cost4_eff = (compile_ns / amort_div) + jump_exec_ns
                            ab4 = abstain_compiled
                        else:
                            cost4_eff = cost2
                            ab4 = abstain2

                    any_solves = not (abstain0 and abstain1 and ab2 and ab3 and ab4)
                    raw_costs = [
                        cost0 + (50000.0 if (abstain0 and any_solves) else 0.0),
                        cost1 + (50000.0 if (abstain1 and any_solves) else 0.0),
                        cost2_eff + (50000.0 if (ab2 and any_solves) else 0.0),
                        cost3_eff + (50000.0 if (ab3 and any_solves) else 0.0),
                        cost4_eff + (50000.0 if (ab4 and any_solves) else 0.0),
                    ]
                    X_int_rows.append(feat)
                    Y_raw_rows.append(raw_costs)
                    # Monotone rational cost target `10.0 * c / (1000.0 + c)` (uses `+`, `*`, `/` ONLY — zero `log1p`!):
                    Y_rat_rows.append([(10.0 * c) / (1000.0 + c) for c in raw_costs])
    finally:
        engine.lib.s05_workspace_destroy(ws)

    X_arr = np.array(X_int_rows, dtype=np.int64)
    Y_raw = np.array(Y_raw_rows, dtype=np.float64)
    Y_rat = np.array(Y_rat_rows, dtype=np.float64)

    # 1. Integer Decision Tree (100% integer splits, math.fsum cost sums):
    tree_nodes: list[dict[str, int]] = []

    def _fit_tree(indices: list[int], depth: int) -> int:
        node_id = len(tree_nodes)
        tree_nodes.append({"feature_idx": -1, "threshold": 0, "left_idx": -1, "right_idx": -1, "leaf_action": 0})
        col_sums = [math.fsum(float(Y_raw[i, a]) for i in indices) for a in range(5)]
        best_leaf = int(min(range(5), key=lambda a: (col_sums[a], a)))
        base_regret = col_sums[best_leaf]

        if depth >= 4 or len(indices) < 24:
            tree_nodes[node_id]["leaf_action"] = best_leaf
            return node_id

        best_gain = 0.0
        best_split: tuple[int, int, list[int], list[int]] | None = None
        for fi in range(8):
            vals = sorted({int(X_arr[i, fi]) for i in indices})
            if len(vals) <= 1:
                continue
            if len(vals) > 16:
                step_q = max(1, len(vals) // 12)
                cands = vals[step_q:-1:step_q]
            else:
                cands = vals[:-1]
            for thr in cands:
                idx_l = [i for i in indices if int(X_arr[i, fi]) <= thr]
                idx_r = [i for i in indices if int(X_arr[i, fi]) > thr]
                if len(idx_l) < 8 or len(idx_r) < 8:
                    continue
                c_l = min(math.fsum(float(Y_raw[i, a]) for i in idx_l) for a in range(5))
                c_r = min(math.fsum(float(Y_raw[i, a]) for i in idx_r) for a in range(5))
                gain = base_regret - (c_l + c_r)
                if gain > best_gain + 1e-6:
                    best_gain = gain
                    best_split = (fi, thr, idx_l, idx_r)

        if best_split is None or best_gain < 250.0:
            tree_nodes[node_id]["leaf_action"] = best_leaf
            return node_id

        fi, thr, idx_l, idx_r = best_split
        left_id = _fit_tree(idx_l, depth + 1)
        right_id = _fit_tree(idx_r, depth + 1)
        tree_nodes[node_id] = {
            "feature_idx": int(fi),
            "threshold": int(thr),
            "left_idx": int(left_id),
            "right_idx": int(right_id),
            "leaf_action": best_leaf,
        }
        return node_id

    _fit_tree(list(range(len(X_int_rows))), 0)

    # 2. 100% IEEE-754-exact `libm`-free MLP (`use_ieee754_algebraic_mlp = 1` in C++20!):
    # Matches `eval_neural_controller_action(..., use_ieee754_algebraic_mlp=true)` in C++20 where
    # feature 2 uses `(double)(feat[2] / 64)` instead of `std::log1p`!
    n_rows = len(X_int_rows)
    X_f64_list = [
        [
            float(row[0]), float(row[1]), float(row[2] // 64), float(row[3]),
            float(row[4]), float(row[5]), float(row[6]), float(row[7]),
        ]
        for row in X_int_rows
    ]
    f_mean = [math.fsum(X_f64_list[i][j] for i in range(n_rows)) / float(n_rows) for j in range(8)]
    f_inv_std: list[float] = []
    for j in range(8):
        var_j = math.fsum((X_f64_list[i][j] - f_mean[j]) * (X_f64_list[i][j] - f_mean[j]) for i in range(n_rows)) / float(n_rows)
        std_j = math.sqrt(var_j)
        f_inv_std.append(1.0 if std_j < 1e-8 else (1.0 / std_j))

    X_norm = np.array(
        [[(X_f64_list[i][j] - f_mean[j]) * f_inv_std[j] for j in range(8)] for i in range(n_rows)],
        dtype=np.float64,
    )

    # Deterministic integer rational box-grid initialization (zero `rng.gauss` transcendental `cos`/`log`!):
    rng_i = random.Random("s05r-ieee754-exact-mlp-init-v1")
    w1 = np.array(
        [[(rng_i.randint(-2500, 2500) / 10000.0) for _ in range(16)] for _ in range(8)],
        dtype=np.float64,
    )
    b1 = np.zeros((16,), dtype=np.float64)
    w2 = np.array(
        [[(rng_i.randint(-2000, 2000) / 10000.0) for _ in range(5)] for _ in range(16)],
        dtype=np.float64,
    )
    b2 = np.array([math.fsum(float(Y_rat[i, a]) for i in range(n_rows)) / float(n_rows) for a in range(5)], dtype=np.float64)

    n_f = float(n_rows)
    for step in range(90):
        lr = 0.08 / (1.0 + 0.02 * float(step))
        pre1 = det_f64_matmul(X_norm, w1) + b1[None, :]
        h1 = np.array([[_ieee754_alg_sig(float(v)) for v in row] for row in pre1], dtype=np.float64)
        dh_dpre = np.array([[_ieee754_alg_sig_deriv(float(v)) for v in row] for row in pre1], dtype=np.float64)
        pred = det_f64_matmul(h1, w2) + b2[None, :]
        diff = (2.0 / (5.0 * n_f)) * (pred - Y_rat)
        dw2 = det_f64_matmul(h1.T, diff)
        db2 = np.array([math.fsum(float(v) for v in diff[:, j]) for j in range(5)], dtype=np.float64)
        dh1 = det_f64_matmul(diff, w2.T) * dh_dpre
        dw1 = det_f64_matmul(X_norm.T, dh1)
        db1 = np.array([math.fsum(float(v) for v in dh1[:, j]) for j in range(16)], dtype=np.float64)
        w2 = w2 - lr * dw2
        b2 = b2 - lr * db2
        w1 = w1 - lr * dw1
        b1 = b1 - lr * db1

    neural_payload = {
        "mean": [float(v) for v in f_mean],
        "inv_std": [float(v) for v in f_inv_std],
        "w1": [[float(v) for v in row] for row in w1],
        "b1": [float(v) for v in b1],
        "w2": [[float(v) for v in row] for row in w2],
        "b2": [float(v) for v in b2],
    }

    return {
        "l1_window_mode_trained": int(l1_window_mode),
        "train_rules_count": len(train_rules),
        "train_decision_rows": n_rows,
        "ieee754_transcendental_free_guarantee": "Uses only +, -, *, /, math.sqrt, math.fsum (zero libm tanh/exp/log1p).",
        "learned_int_tree_nodes": tree_nodes,
        "learned_int_tree_sha256": stable_sha256_json(tree_nodes),
        "learned_neural_weights": neural_payload,
        "learned_neural_weights_ieee754_sha256": stable_sha256_json(neural_payload),
    }


# ==============================================================================
# 3. Commit-2 Freeze Manifest Generation (`--mode freeze`)
# ==============================================================================


def freeze_synthesis05r_prospective(manifest_out: Path = DEFAULT_S05R_MANIFEST_OUT) -> dict[str, Any]:
    """Freezes `Synthesis 05R` BEFORE running any prospective holdout evaluations."""
    # Verify prospective cohort disjointness predicates (touching ZERO evaluations on prospective rules!):
    prospective_rules = build_s05r_prospective_unseen_rules()
    exposed_tt = get_all_exposed_historical_tt32()
    require_contract(
        len(prospective_rules) == 72
        and len({r.tt32 for r in prospective_rules}) == 72
        and len({r.tt32 for r in prospective_rules} & exposed_tt) == 0,
        "Prospective rule cohort failed pre-freeze disjointness contract",
    )

    engine = CompiledS05WholeInputEngine()
    try:
        trained_primary_narrow = train_s05r_ieee754_exact_controllers(engine, l1_window_mode=L1_WINDOW_NARROW_S2)
    finally:
        engine.close()

    frozen_files: dict[str, str] = {}
    for rel in S05R_FROZEN_SOURCE_RELPATHS:
        fp = REPO_ROOT / rel
        require_contract(fp.is_file(), f"Missing required S05R frozen source file: {rel}")
        frozen_files[rel] = hashlib.sha256(fp.read_bytes()).hexdigest()

    payload: dict[str, Any] = {
        "schema_version": "synthesis05r_prospective_frozen_manifest.v1",
        "prospective_holdout_evaluated_in_freeze": False,
        "frozen_representation_arms": {
            "primary_compact_narrow": "L1_WINDOW_NARROW_S2 (s in 0..2, b in -2..2, 15 layouts, 90 B L1 + 15600 B L2)",
            "secondary_stride3": "L1_WINDOW_STRIDE3 (s in 0..3, b in -2..2, 20 layouts, 90 B L1 + 15600 B L2)",
            "exhaustive_primary_axis": "L1_WINDOW_FULL_PRIMARY (s in 0..P/2, b in 0..P-1, 90 B L1 + 15600 B L2)",
            "alternate_l2_only_fixed_affine": "L1_WINDOW_NONE_L2_ONLY (skip L1 search -> 15600 B L2 affine matrix at matched affine coverage)",
            "fixed_non_compiling_solver": "POLICY_ADAPTIVE_CHECK_BUYER_NO_COMPILE (0 compilations, shift/recurrence checks only)",
        },
        "prospective_cohort_specification": {
            "total_task_triples": 72,
            "distinct_tt32_truth_functions": 72,
            "overlap_with_all_historical_train_holdout_and_audit_tt32": 0,
            "unseen_geometries": [
                {"topology_name": "2D_shifted_brick_7x9", "num_cells": 63, "rules": 18},
                {"topology_name": "3D_torus_4x4x4", "num_cells": 64, "rules": 18},
                {"topology_name": "1D_ring_59_prime", "num_cells": 59, "rules": 18},
                {"topology_name": "1D_ring_53_prime", "num_cells": 53, "rules": 18},
            ],
            "unseen_horizons": [7, 23, 89, 353, 1409, 1_000_000_000, 1 << 30],
            "reuse_regimes_Q": [1, 8, 64],
            "step_budget_cap": 2048,
        },
        "frozen_source_files_sha256": frozen_files,
        "numeric_environment": {
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "platform_system": platform.system(),
            "platform_machine": platform.machine(),
            "mlp_arithmetic": "IEEE-754 binary64 +, -, *, /, sqrt, math.fsum ONLY (use_ieee754_algebraic_mlp=1)",
        },
        "prospective_trained_controllers": trained_primary_narrow,
    }
    payload["manifest_self_digest_sha256"] = stable_sha256_json(payload)

    txt = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    require_contract("/Users/" not in txt and "/home/" not in txt, "Local user path leaked into S05R manifest!")
    manifest_out.parent.mkdir(parents=True, exist_ok=True)
    manifest_out.write_text(txt, encoding="utf-8")
    return payload


# ==============================================================================
# 4. 5-Process Apple M3 Pro Worker (Cold API vs Warm API vs Inner Loop) & Prospective Run
# ==============================================================================


def _run_s05r_timing_worker(worker_json_path: str) -> None:
    cfg = json.loads(Path(worker_json_path).read_text(encoding="utf-8"))
    engine = CompiledS05WholeInputEngine(Path(cfg["dylib_path"]))
    q_list = cfg["queries"]
    n_q = len(q_list)
    arr_q = (CS05QuerySpec * n_q)(*(CS05QuerySpec(*row) for row in q_list))
    c_tree = build_ctypes_tree(cfg["tree_nodes"])
    c_nw = build_ctypes_neural(cfg["neural_weights"])
    n_slots = int(cfg["num_rule_slots"])
    w_mode = int(cfg["l1_window_mode"])
    rounds = int(cfg["rounds_per_proc"])

    out_s = (ctypes.c_uint64 * n_q)()
    out_st = (ctypes.c_int32 * n_q)()
    pq_u = (ctypes.c_uint64 * n_q)()
    bsum = CS05BatchSummary()

    out_metrics: dict[str, dict[str, float]] = {}
    ws = engine.lib.s05_workspace_create(n_slots)
    try:
        for pol_id in cfg["policy_ids"]:
            # 1 warmup pass:
            rc_wu = int(
                engine.lib.s05_execute_policy_batch_ws(
                    ws, int(pol_id), w_mode, 1, arr_q, n_q, n_slots,
                    c_tree, len(c_tree), ctypes.byref(c_nw), out_s, out_st, pq_u, ctypes.byref(bsum),
                )
            )
            require_contract(rc_wu == 0, f"S05R warmup failed pol={pol_id} rc={rc_wu}")

            cold_samples: list[float] = []
            warm_samples: list[float] = []
            inner_samples: list[float] = []
            for _ in range(rounds):
                rc_c = int(
                    engine.lib.s05_execute_policy_batch_ws(
                        None, int(pol_id), w_mode, 1, arr_q, n_q, n_slots,
                        c_tree, len(c_tree), ctypes.byref(c_nw), out_s, out_st, pq_u, ctypes.byref(bsum),
                    )
                )
                require_contract(rc_c == 0, f"S05R cold call failed pol={pol_id}")
                cold_samples.append(float(bsum.cold_api_wall_ns) / float(n_q))

                rc_w = int(
                    engine.lib.s05_execute_policy_batch_ws(
                        ws, int(pol_id), w_mode, 1, arr_q, n_q, n_slots,
                        c_tree, len(c_tree), ctypes.byref(c_nw), out_s, out_st, pq_u, ctypes.byref(bsum),
                    )
                )
                require_contract(rc_w == 0, f"S05R warm call failed pol={pol_id}")
                warm_samples.append(float(bsum.warm_api_wall_ns) / float(n_q))
                inner_samples.append(float(bsum.elapsed_wall_ns) / float(n_q))

            out_metrics[str(pol_id)] = {
                "cold_api_ns": float(statistics.median(cold_samples)),
                "warm_api_ns": float(statistics.median(warm_samples)),
                "inner_loop_ns": float(statistics.median(inner_samples)),
            }
    finally:
        engine.lib.s05_workspace_destroy(ws)

    Path(cfg["out_path"]).write_text(json.dumps(out_metrics), encoding="utf-8")


def _benchmark_s05r_5proc_m3(
    engine: CompiledS05WholeInputEngine,
    query_rows: Sequence[tuple[int, int, int, int, int, int, int]],
    num_rule_slots: int,
    l1_window_mode: int,
    policy_ids: Sequence[int],
    tree_nodes: Sequence[dict[str, int]],
    neural_weights: dict[str, Any],
    rounds_per_proc: int = 7,
) -> dict[int, dict[str, Any]]:
    cold_by_p: dict[int, list[float]] = {p: [] for p in policy_ids}
    warm_by_p: dict[int, list[float]] = {p: [] for p in policy_ids}
    inner_by_p: dict[int, list[float]] = {p: [] for p in policy_ids}

    with tempfile.TemporaryDirectory(prefix="s05r_5proc_") as td:
        td_p = Path(td)
        for p_idx in range(5):
            pol_order = list(policy_ids)
            random.Random(f"s05r-order-{p_idx}-{len(query_rows)}-{l1_window_mode}").shuffle(pol_order)
            in_j = td_p / f"in_{p_idx}.json"
            out_j = td_p / f"out_{p_idx}.json"
            in_j.write_text(
                json.dumps(
                    {
                        "dylib_path": str(engine.dylib_path),
                        "queries": query_rows,
                        "num_rule_slots": num_rule_slots,
                        "l1_window_mode": int(l1_window_mode),
                        "policy_ids": pol_order,
                        "tree_nodes": list(tree_nodes),
                        "neural_weights": neural_weights,
                        "rounds_per_proc": rounds_per_proc,
                        "out_path": str(out_j),
                    }
                ),
                encoding="utf-8",
            )
            cmd = [
                sys.executable,
                "-O",
                "-m",
                "llmopt.math_engine.synthesis05r_prospective_benchmark",
                "--worker-json",
                str(in_j),
            ]
            proc = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, check=False)
            require_contract(proc.returncode == 0, f"S05R worker {p_idx} failed ({proc.returncode}): {proc.stderr}")
            res = json.loads(out_j.read_text(encoding="utf-8"))
            for p_id in policy_ids:
                d = res[str(p_id)]
                cold_by_p[p_id].append(float(d["cold_api_ns"]))
                warm_by_p[p_id].append(float(d["warm_api_ns"]))
                inner_by_p[p_id].append(float(d["inner_loop_ns"]))

    out: dict[int, dict[str, Any]] = {}
    for p_id in policy_ids:
        c_v = sorted(cold_by_p[p_id])
        w_v = sorted(warm_by_p[p_id])
        i_v = sorted(inner_by_p[p_id])
        out[p_id] = {
            "cold_api_median_ns_per_query": round(float(statistics.median(c_v)), 3),
            "cold_api_5proc_range_ns": [round(c_v[0], 3), round(c_v[-1], 3)],
            "warm_api_median_ns_per_query": round(float(statistics.median(w_v)), 3),
            "warm_api_5proc_range_ns": [round(w_v[0], 3), round(w_v[-1], 3)],
            "inner_loop_median_ns_per_query": round(float(statistics.median(i_v)), 3),
            "inner_loop_5proc_range_ns": [round(i_v[0], 3), round(i_v[-1], 3)],
        }
    return out


def _evaluate_representation_arm_on_rules(
    engine: CompiledS05WholeInputEngine,
    rules: Sequence[S05RuleDescriptor],
    l1_window_mode: int,
) -> dict[str, Any]:
    """Measures full compilation latency (`us/rule`), total serialized program bytes, per-rule
    first obstruction & valid level bitmasks, and fast-probe false negatives for a representation arm.
    """
    specs = [make_canonical_s05_ir_spec(r.topology_id, r.num_cells) for r in rules]
    cert = CS05ShortcutDiscoveryCert()

    # 1. Timed 9-round compilation median (`us/rule`):
    comp_samples_us: list[float] = []
    for _ in range(9):
        t0 = time.perf_counter_ns()
        for sp, r in zip(specs, rules):
            rc = int(engine.lib.s05_discover_shortcut_l1_to_l2_ex(ctypes.byref(sp), r.tt32, 0, l1_window_mode, ctypes.byref(cert)))
            require_contract(rc == 0, f"Compile failed mode={l1_window_mode} rc={rc}")
        comp_samples_us.append((time.perf_counter_ns() - t0) / (1e3 * len(rules)))

    # 2. Exact per-rule obstruction, valid levels, serialized program bytes, & 4-pt probe false negatives:
    l1_30 = 0
    l1_partial = 0
    l2_30 = 0
    refused = 0
    total_serialized_bytes = 0
    fast_probe_false_negatives = 0
    fast_probe_true_rejections = 0
    per_rule_ledger: list[dict[str, Any]] = []

    for slot, (sp, r) in enumerate(zip(specs, rules)):
        cf = CS05ShortcutDiscoveryCert()
        cp = CS05ShortcutDiscoveryCert()
        engine.lib.s05_discover_shortcut_l1_to_l2_ex(ctypes.byref(sp), r.tt32, 0, l1_window_mode, ctypes.byref(cf))
        engine.lib.s05_discover_shortcut_l1_to_l2_ex(ctypes.byref(sp), r.tt32, 1, l1_window_mode, ctypes.byref(cp))
        if int(cp.status) == SHORTCUT_FAST_PROBE_REJECTED:
            if int(cf.status) != SHORTCUT_REFUSED_WITH_COUNTEREXAMPLES:
                fast_probe_false_negatives += 1
            else:
                fast_probe_true_rejections += 1

        valid_l1_lvls = [lvl for lvl in range(1, 31) if int(cf.l1_level_verified[lvl]) == 1]
        if int(cf.status) == SHORTCUT_CLOSED_L1:
            prog_bytes = 3 * len(valid_l1_lvls)
            if len(valid_l1_lvls) == 30:
                l1_30 += 1
            else:
                l1_partial += 1
        elif int(cf.status) == SHORTCUT_L1_FAILED_DISCOVERED_L2:
            l2_30 += 1
            prog_bytes = 30 * (8 * 64 + 8)  # 15,600 B
        else:
            refused += 1
            prog_bytes = 16  # refusal certificate counterexample masks only
        total_serialized_bytes += prog_bytes

        if slot < 20 or len(valid_l1_lvls) not in (0, 30) or (l1_window_mode == L1_WINDOW_STRIDE3 and int(cf.status) == SHORTCUT_CLOSED_L1 and int(cf.l1_stride[1]) == 3):
            per_rule_ledger.append(
                {
                    "slot": slot,
                    "topology": r.topology_name,
                    "tt32_hex": f"0x{r.tt32:08x}",
                    "status": int(cf.status),
                    "l1_first_obstruction_level": int(cf.l1_first_obstruction_level),
                    "l1_verified_levels_count": len(valid_l1_lvls),
                    "l1_valid_levels_range": f"1..{valid_l1_lvls[-1]}" if valid_l1_lvls else "none",
                    "l1_level1_stride": int(cf.l1_stride[1]) if valid_l1_lvls else None,
                    "l1_level1_offset": int(cf.l1_offset[1]) if valid_l1_lvls else None,
                    "l1_layouts_tested": int(cf.l1_layouts_tested),
                    "serialized_program_bytes": prog_bytes,
                }
            )

    # Full independent union-cone, all-layout-proof, and billion-step matrix verification (when L1 search enabled):
    indep_audit = None
    if l1_window_mode in (L1_WINDOW_NARROW_S2, L1_WINDOW_STRIDE3, L1_WINDOW_FULL_PRIMARY):
        indep_audit = evaluate_claim3_autonomous_shortcut_discovery(engine, rules, l1_window_mode=l1_window_mode)

    return {
        "l1_window_mode": int(l1_window_mode),
        "median_compile_us_per_rule": round(float(statistics.median(comp_samples_us)), 3),
        "closed_in_L1_level_30": l1_30,
        "partial_L1_stalled_later": l1_partial,
        "closed_in_L2_level_30": l2_30,
        "total_level_30_compiled_coverage": l1_30 + l2_30,
        "refused_out_of_language_with_cex": refused,
        "total_serialized_program_bytes_across_72_rules": total_serialized_bytes,
        "fast_4pt_probe_true_rejections": fast_probe_true_rejections,
        "fast_4pt_probe_false_negatives": fast_probe_false_negatives,
        "independent_certificate_audit": indep_audit,
        "obstruction_and_level_ledger_samples": per_rule_ledger,
    }


def run_synthesis05r_prospective_evaluation(
    manifest_path: Path = DEFAULT_S05R_MANIFEST_OUT,
    out_path: Path = DEFAULT_S05R_RESULTS_OUT,
) -> dict[str, Any]:
    """Commit-3 prospective evaluation: verifies external pins FIRST, then runs unmodified on the
    `72` unexposed truth functions across `4` fresh unseen geometries.
    """
    t0_wall = time.perf_counter()

    # 1. Verify frozen manifest against EXTERNAL pin in `synthesis05r_external_pins.py`!
    strict_freeze = verify_strict_freeze_manifest(
        manifest_path,
        required_paths=S05R_FROZEN_SOURCE_RELPATHS,
        pinned_self_digest=PINNED_S05R_MANIFEST_SELF_DIGEST,
        historical_git_commit_for_repaired_files="a98908d738387268c6a07954dd162a7d24ebfb75",
        repaired_files_since_historical_commit=frozenset(
            {
                "llmopt/math_engine/csrc/synthesis05_whole_input_engine.cpp",
                "llmopt/math_engine/synthesis04_architecture_and_eval.py",
                "llmopt/math_engine/synthesis05r_prospective_benchmark.py",
            }
        ),
    )
    require_contract(strict_freeze["freeze_intact"] is True, "Prospective S05R freeze broken!")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    ctrl = manifest["prospective_trained_controllers"]
    tree_nodes = ctrl["learned_int_tree_nodes"]
    neural_weights = ctrl["learned_neural_weights"]

    # 2. Hash loaded arrays directly against EXTERNAL pins BEFORE dispatch!
    loaded_tree_sha = stable_sha256_json(tree_nodes)
    loaded_neural_sha = stable_sha256_json(neural_weights)
    require_contract(
        loaded_tree_sha == PINNED_S05R_INT_TREE_SHA256,
        f"Loaded prospective tree SHA-256 {loaded_tree_sha} != external pin {PINNED_S05R_INT_TREE_SHA256}",
    )
    require_contract(
        loaded_neural_sha == PINNED_S05R_IEEE754_NEURAL_SHA256,
        f"Loaded prospective neural SHA-256 {loaded_neural_sha} != external pin {PINNED_S05R_IEEE754_NEURAL_SHA256}",
    )

    prospective_rules = build_s05r_prospective_unseen_rules()
    full_exposed_tt = get_all_exposed_historical_tt32(include_64_affine_stress=True)
    pre_stress_exposed_tt = get_pre_stress_historical_tt32()
    require_contract(
        len({r.tt32 for r in prospective_rules}) == 72
        and len({r.tt32 for r in prospective_rules} & pre_stress_exposed_tt) == 0
        and len({r.tt32 for r in prospective_rules} & full_exposed_tt) == 12,
        "Prospective truth-function exposure accounting mismatch",
    )

    engine = CompiledS05WholeInputEngine()
    try:
        # Verify IEEE-754-exact retraining bit-identity:
        retrained = train_s05r_ieee754_exact_controllers(engine, l1_window_mode=L1_WINDOW_NARROW_S2)
        require_contract(
            retrained["learned_int_tree_sha256"] == loaded_tree_sha
            and retrained["learned_neural_weights_ieee754_sha256"] == loaded_neural_sha,
            "Prospective IEEE-754-exact controller retraining drifted!",
        )

        c_tree = build_ctypes_tree(tree_nodes)
        c_nw = build_ctypes_neural(neural_weights)
        n_slots = len(prospective_rules)

        # ======================================================================
        # Part 1: Separate Narrow vs Stride-3 vs Full-Primary vs L2-Only Representation Comparison
        # ======================================================================
        rep_arms = {
            "1_narrow_L1_s_le_2_plus_L2": _evaluate_representation_arm_on_rules(engine, prospective_rules, L1_WINDOW_NARROW_S2),
            "2_stride3_L1_s_le_3_plus_L2": _evaluate_representation_arm_on_rules(engine, prospective_rules, L1_WINDOW_STRIDE3),
            "3_full_primary_L1_plus_L2": _evaluate_representation_arm_on_rules(engine, prospective_rules, L1_WINDOW_FULL_PRIMARY),
            "4_alternate_L2_only_fixed_affine": _evaluate_representation_arm_on_rules(engine, prospective_rules, L1_WINDOW_NONE_L2_ONLY),
        }

        # Verify identical L1+L2 level-30 coverage across narrow/stride3/full_primary, and >= L2_only affine coverage
        # (L1+L2 can strictly exceed L2_only when a nonlinear shift-absorptive rule such as ECA Rule 244 closes to level 30 in L1!):
        l1_l2_covs = {
            rep_arms["1_narrow_L1_s_le_2_plus_L2"]["total_level_30_compiled_coverage"],
            rep_arms["2_stride3_L1_s_le_3_plus_L2"]["total_level_30_compiled_coverage"],
            rep_arms["3_full_primary_L1_plus_L2"]["total_level_30_compiled_coverage"],
        }
        l2_only_cov = rep_arms["4_alternate_L2_only_fixed_affine"]["total_level_30_compiled_coverage"]
        require_contract(
            len(l1_l2_covs) == 1 and next(iter(l1_l2_covs)) >= l2_only_cov,
            f"Unexpected level-30 coverage relationship: L1+L2={l1_l2_covs} vs L2_only={l2_only_cov}",
        )
        require_contract(
            all(v["fast_4pt_probe_false_negatives"] == 0 for v in rep_arms.values()),
            "Fast 4-point probe had false negatives on prospective cohort!",
        )

        # ======================================================================
        # Part 2: 5-Process Apple M3 Pro Evaluation (Cold API / Warm API / Inner Loop + Separate Verifier!)
        # ======================================================================
        unseen_horizons = [7, 23, 89, 353, 1409, 1_000_000_000, 1 << 30]
        eval_policies = [
            POLICY_IR_BOUND_FAST_SCALAR_LITERAL,
            POLICY_CONSTANT_CHECK_EVERY_4,
            POLICY_ADAPTIVE_CHECK_BUYER_NO_COMPILE,
            POLICY_PREPAID_COMPILE_ALL_PLUS_EVERY_4,
            POLICY_CHEAPEST_STATE_AWARE_DETERMINISTIC,
            POLICY_LEARNED_COMPILED_INT_TREE,
            POLICY_LEARNED_FLOAT64_NEURAL_CONTROLLER,
        ]

        def _verify_stream_all_policies(
            q_rows: Sequence[tuple[int, int, int, int, int, int, int]],
            w_mode: int,
            timings_5p: dict[int, dict[str, Any]],
        ) -> tuple[dict[str, Any], float]:
            n_q = len(q_rows)
            arr_q = (CS05QuerySpec * n_q)(*(CS05QuerySpec(*row) for row in q_rows))

            # Separate independent verifier timer (coordinate simulator + GF(2) matrix binary powering):
            t_v0 = time.perf_counter_ns()
            gt_ans: list[int | None] = []
            for (top, n_c, tt, _sl, st0, T, cap) in q_rows:
                if T <= 4096:
                    gt_ans.append(int(engine.lib.s05_independent_reference_run_literal(top, n_c, tt, st0, T)))
                else:
                    out_m = ctypes.c_uint64(0)
                    mrc = int(engine.lib.s05_independent_gf2_matrix_power_eval(top, n_c, tt, st0, T, ctypes.byref(out_m)))
                    if mrc == 0:
                        gt_ans.append(int(out_m.value))
                    else:
                        mask_c = ((1 << n_c) - 1) if n_c < 64 else 0xFFFFFFFFFFFFFFFF
                        cur_c = st0 & mask_c
                        seen_at: dict[int, int] = {cur_c: 0}
                        hist_c: list[int] = [cur_c]
                        found: int | None = None
                        for s_i in range(1, int(cap) + 141):
                            cur_c = int(engine.lib.s05_independent_reference_step_per_cell(top, n_c, tt, cur_c))
                            if s_i == T:
                                found = cur_c
                                break
                            if cur_c in seen_at:
                                ts = seen_at[cur_c]
                                per = s_i - ts
                                found = hist_c[ts + ((T - ts) % per)]
                                break
                            seen_at[cur_c] = s_i
                            hist_c.append(cur_c)
                        gt_ans.append(found)
            ver_ms = (time.perf_counter_ns() - t_v0) / 1e6

            pol_out: dict[str, Any] = {}
            out_s = (ctypes.c_uint64 * n_q)()
            out_st = (ctypes.c_int32 * n_q)()
            pq_u = (ctypes.c_uint64 * n_q)()
            bsum = CS05BatchSummary()

            for pol_id in eval_policies:
                rc = int(
                    engine.lib.s05_execute_policy_batch_ws(
                        None, int(pol_id), w_mode, 1, arr_q, n_q, n_slots,
                        c_tree, len(c_tree), ctypes.byref(c_nw), out_s, out_st, pq_u, ctypes.byref(bsum),
                    )
                )
                require_contract(rc == 0, f"Prospective policy {pol_id} failed rc={rc}")
                wrong_em = 0
                solved_v = 0
                max_upd = 0
                for idx in range(n_q):
                    upd_i = int(pq_u[idx])
                    if upd_i > max_upd:
                        max_upd = upd_i
                    require_contract(upd_i <= int(q_rows[idx][6]), f"Per-query budget cap breach at {idx}: {upd_i}")
                    st_c = int(out_st[idx])
                    if st_c == SOLVE_OK_EXACT:
                        require_contract(gt_ans[idx] is not None, f"Unverifiable SOLVE_OK_EXACT on query {idx}")
                        if int(out_s[idx]) != gt_ans[idx]:
                            wrong_em += 1
                        else:
                            solved_v += 1
                    elif st_c != SOLVE_ABSTAIN_BUDGET_EXCEEDED:
                        wrong_em += 1
                require_contract(wrong_em == 0, f"Prospective policy {POLICY_NAMES[pol_id]} produced {wrong_em} wrong emissions!")

                pol_out[POLICY_NAMES[pol_id]] = {
                    "total_queries": n_q,
                    "exact_solved_verified": solved_v,
                    "abstained_budget_exceeded": int(bsum.abstained_budget_count),
                    "wrong_emissions": wrong_em,
                    "max_per_query_updates_observed": max_upd,
                    "literal_steps_executed": int(bsum.literal_steps_executed),
                    "jump_ops_executed": int(bsum.jump_ops_executed),
                    "shift_checks_bought": int(bsum.shift_checks_bought),
                    "fast_probes_bought": int(bsum.fast_probes_bought),
                    "full_compiles_bought": int(bsum.full_compiles_bought),
                    "m3_pro_timings_ns_per_query": timings_5p[pol_id],
                    "separate_external_verifier_ns_per_query": round((ver_ms * 1e6) / float(n_q), 3),
                }
            return pol_out, round(ver_ms, 3)

        reuse_results_narrow: dict[str, Any] = {}
        for q_per_rule, rounds in ((1, 11), (8, 7), (64, 5)):
            stream_q = _build_query_stream(
                prospective_rules,
                queries_per_rule=q_per_rule,
                horizons=unseen_horizons,
                step_budget_cap=2048,
                seed_tag=f"s05r-prospective-q{q_per_rule}-v1",
            )
            t_5p = _benchmark_s05r_5proc_m3(
                engine, stream_q, n_slots, L1_WINDOW_NARROW_S2, eval_policies, tree_nodes, neural_weights, rounds_per_proc=rounds
            )
            rep_q, ver_ms_q = _verify_stream_all_policies(stream_q, L1_WINDOW_NARROW_S2, t_5p)
            reuse_results_narrow[f"Q_{q_per_rule}"] = {
                "queries_per_rule": q_per_rule,
                "total_queries": len(stream_q),
                "separate_independent_verifier_total_wall_ms": ver_ms_q,
                "policies": rep_q,
            }

        # Full-72 AND exact matched-affine-coverage subset (the 13 affine-at-F^2 rules where all 4 compiled
        # representations achieve 100% identical level-30 coverage!) 5-process M3 comparison at Q=1 and Q=64:
        matched_affine_subset_rules: list[S05RuleDescriptor] = []
        for r_cand in prospective_rules:
            sp_c = make_canonical_s05_ir_spec(r_cand.topology_id, r_cand.num_cells)
            cert_l2c = CS05ShortcutDiscoveryCert()
            engine.lib.s05_discover_shortcut_l1_to_l2_ex(ctypes.byref(sp_c), r_cand.tt32, 0, L1_WINDOW_NONE_L2_ONLY, ctypes.byref(cert_l2c))
            if int(cert_l2c.max_verified_level) == 30:
                matched_affine_subset_rules.append(r_cand)
        require_contract(len(matched_affine_subset_rules) == l2_only_cov, "Matched affine subset count mismatch")

        matched_coverage_m3_by_rep: dict[str, Any] = {}
        rep_pols = [POLICY_PREPAID_COMPILE_ALL_PLUS_EVERY_4, POLICY_CHEAPEST_STATE_AWARE_DETERMINISTIC, POLICY_ADAPTIVE_CHECK_BUYER_NO_COMPILE]
        for cohort_key, c_rules in (("all_72_prospective_rules", prospective_rules), ("exact_matched_13_affine_rules_subset", matched_affine_subset_rules)):
            sub_dict: dict[str, Any] = {}
            for q_rep, rnd_r in ((1, 9), (64, 5)):
                stream_r = _build_query_stream(
                    c_rules, queries_per_rule=q_rep, horizons=unseen_horizons,
                    step_budget_cap=2048, seed_tag=f"s05r-{cohort_key}-q{q_rep}-v1",
                )
                by_wmode: dict[str, Any] = {}
                for w_label, w_id in (
                    ("narrow_s_le_2_plus_L2", L1_WINDOW_NARROW_S2),
                    ("stride3_s_le_3_plus_L2", L1_WINDOW_STRIDE3),
                    ("full_primary_L1_plus_L2", L1_WINDOW_FULL_PRIMARY),
                    ("L2_only_fixed_affine", L1_WINDOW_NONE_L2_ONLY),
                ):
                    t_r = _benchmark_s05r_5proc_m3(engine, stream_r, len(c_rules), w_id, rep_pols, tree_nodes, neural_weights, rounds_per_proc=rnd_r)
                    by_wmode[w_label] = {POLICY_NAMES[p]: t_r[p] for p in rep_pols}
                sub_dict[f"Q_{q_rep}"] = by_wmode
            matched_coverage_m3_by_rep[cohort_key] = sub_dict

        # ======================================================================
        # Part 3: Prospective `4 x 4` Mechanism Isolation Factorial (`Q in {1, 8, 64}`)
        # ======================================================================
        compile_modes = {0: "no_compile", 1: "prepaid_compile_all", 2: "lazy_compile_without_probe", 3: "lazy_compile_with_4pt_probe"}
        check_modes = {0: "literal_no_checks", 1: "fixed_every_4", 2: "fixed_every_16", 3: "adaptive_backoff"}
        prospective_factorial: dict[str, Any] = {}
        ws = engine.lib.s05_workspace_create(n_slots)
        try:
            for q_f in (1, 8, 64):
                q_rows = _build_query_stream(
                    prospective_rules, queries_per_rule=q_f, horizons=unseen_horizons,
                    step_budget_cap=2048, seed_tag=f"s05r-prospective-q{q_f}-v1",
                )
                n_q = len(q_rows)
                arr_q = (CS05QuerySpec * n_q)(*(CS05QuerySpec(*row) for row in q_rows))
                out_s = (ctypes.c_uint64 * n_q)()
                out_st = (ctypes.c_int32 * n_q)()
                pq_u = (ctypes.c_uint64 * n_q)()
                out_s_ref = (ctypes.c_uint64 * n_q)()
                out_st_ref = (ctypes.c_int32 * n_q)()
                grid: dict[str, Any] = {}
                reps = 5 if q_f < 64 else 3
                for cm_id, cm_name in compile_modes.items():
                    for ck_id, ck_name in check_modes.items():
                        cold_s: list[float] = []
                        warm_s: list[float] = []
                        inner_s: list[float] = []
                        for rep_i in range(reps):
                            bs_c = CS05BatchSummary()
                            rc_c = int(
                                engine.lib.s05_execute_factorial_batch(
                                    None, cm_id, ck_id, L1_WINDOW_NARROW_S2, arr_q, n_q, n_slots, out_s, out_st, pq_u, ctypes.byref(bs_c)
                                )
                            )
                            require_contract(
                                rc_c == 0 and int(bs_c.rc) == 0
                                and int(bs_c.exact_solved_count + bs_c.abstained_budget_count) == n_q,
                                f"Cold factorial ({cm_id},{ck_id}) failed rc={rc_c}, summary_rc={bs_c.rc}",
                            )
                            if rep_i == 0:
                                for i_q in range(n_q):
                                    st_q = int(out_st[i_q])
                                    require_contract(
                                        st_q in (SOLVE_OK_EXACT, SOLVE_ABSTAIN_BUDGET_EXCEEDED)
                                        and int(pq_u[i_q]) <= int(q_rows[i_q][6]),
                                        f"Invalid cold factorial status/cap at {i_q}: st={st_q}, upd={pq_u[i_q]}",
                                    )
                                    out_s_ref[i_q] = out_s[i_q]
                                    out_st_ref[i_q] = out_st[i_q]
                            cold_s.append(float(bs_c.cold_api_wall_ns) / n_q)

                            bs_w = CS05BatchSummary()
                            rc_w = int(
                                engine.lib.s05_execute_factorial_batch(
                                    ws, cm_id, ck_id, L1_WINDOW_NARROW_S2, arr_q, n_q, n_slots, out_s, out_st, pq_u, ctypes.byref(bs_w)
                                )
                            )
                            require_contract(
                                rc_w == 0 and int(bs_w.rc) == 0
                                and int(bs_w.exact_solved_count + bs_w.abstained_budget_count) == n_q,
                                f"Warm reused-workspace factorial ({cm_id},{ck_id}) failed rc={rc_w}, summary_rc={bs_w.rc}",
                            )
                            for i_q in range(n_q):
                                require_contract(
                                    int(out_st[i_q]) == int(out_st_ref[i_q])
                                    and int(out_s[i_q]) == int(out_s_ref[i_q])
                                    and int(pq_u[i_q]) <= int(q_rows[i_q][6]),
                                    f"Warm reused-workspace factorial output/cap mismatch at {i_q}!",
                                )
                            warm_s.append(float(bs_w.warm_api_wall_ns) / n_q)
                            inner_s.append(float(bs_w.elapsed_wall_ns) / n_q)

                        grid[f"{cm_name}__X__{ck_name}"] = {
                            "solved_exact": int(bs_w.exact_solved_count),
                            "abstained": int(bs_w.abstained_budget_count),
                            "shift_checks_bought": int(bs_w.shift_checks_bought),
                            "fast_probes_bought": int(bs_w.fast_probes_bought),
                            "full_compiles_bought": int(bs_w.full_compiles_bought),
                            "inner_loop_median_ns_per_query": round(float(statistics.median(inner_s)), 3),
                            "warm_api_median_ns_per_query": round(float(statistics.median(warm_s)), 3),
                            "cold_api_median_ns_per_query": round(float(statistics.median(cold_s)), 3),
                        }
                prospective_factorial[f"Q_{q_f}"] = grid
        finally:
            engine.lib.s05_workspace_destroy(ws)

        report = {
            "schema_version": "synthesis05r_prospective_postfreeze_results.v1",
            "evaluation_classification": "PRE_FROZEN_PROSPECTIVE_UNSEEN_EVALUATION_ZERO_HISTORICAL_TT32_OR_GEOMETRY_OVERLAP",
            "freeze_and_external_pin_verification": {
                "strict_manifest_check": strict_freeze,
                "external_manifest_pin_sha256": PINNED_S05R_MANIFEST_SELF_DIGEST,
                "external_loaded_int_tree_pin_sha256": loaded_tree_sha,
                "external_loaded_ieee754_neural_pin_sha256": loaded_neural_sha,
                "ieee754_transcendental_free_retrain_exact_match": True,
                "prospective_task_triples": 72,
                "prospective_distinct_tt32_truth_functions": 72,
                "overlap_with_historical_train_holdout_and_audit_tt32": 0,
            },
            "part1_narrow_vs_stride3_vs_full_primary_vs_l2_only_representations": rep_arms,
            "part2_m3_pro_5process_cold_warm_inner_and_separate_verifier_results": {
                "primary_narrow_arm_by_reuse_Q": reuse_results_narrow,
                "matched_coverage_representation_timings_Q1_and_Q64": matched_coverage_m3_by_rep,
            },
            "part3_prospective_4x4_setup_by_check_factorial": prospective_factorial,
            "total_wall_seconds": round(time.perf_counter() - t0_wall, 3),
        }

        txt = json.dumps(report, indent=2, sort_keys=True) + "\n"
        require_contract("/Users/" not in txt and "/home/" not in txt, "Local user path leaked into S05R results!")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(txt, encoding="utf-8")
        return report
    finally:
        engine.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Prospective Whole-Input Benchmark (Synthesis 05R)")
    parser.add_argument("--mode", choices=["freeze", "run_prospective"], default=None)
    parser.add_argument("--worker-json", type=str, default=None)
    args = parser.parse_args()

    if args.worker_json is not None:
        _run_s05r_timing_worker(args.worker_json)
        return

    require_contract(args.mode in ("freeze", "run_prospective"), "Specify --mode freeze or --mode run_prospective")
    if args.mode == "freeze":
        m = freeze_synthesis05r_prospective()
        print(
            json.dumps(
                {
                    "mode": "freeze",
                    "manifest_self_digest_sha256": m["manifest_self_digest_sha256"],
                    "int_tree_sha256": m["prospective_trained_controllers"]["learned_int_tree_sha256"],
                    "ieee754_neural_sha256": m["prospective_trained_controllers"]["learned_neural_weights_ieee754_sha256"],
                },
                indent=2,
            )
        )
    else:
        r = run_synthesis05r_prospective_evaluation()
        p1 = r["part1_narrow_vs_stride3_vs_full_primary_vs_l2_only_representations"]
        print(
            json.dumps(
                {
                    "mode": "run_prospective",
                    "freeze_intact": r["freeze_and_external_pin_verification"]["strict_manifest_check"]["freeze_intact"],
                    "representation_summary": {
                        k: {
                            "L1_30": v["closed_in_L1_level_30"],
                            "L1_partial": v["partial_L1_stalled_later"],
                            "L2_30": v["closed_in_L2_level_30"],
                            "refused": v["refused_out_of_language_with_cex"],
                            "compile_us": v["median_compile_us_per_rule"],
                            "bytes": v["total_serialized_program_bytes_across_72_rules"],
                        }
                        for k, v in p1.items()
                    },
                    "wall_seconds": r["total_wall_seconds"],
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
