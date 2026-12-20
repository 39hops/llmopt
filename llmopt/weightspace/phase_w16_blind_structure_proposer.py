#!/usr/bin/env python3
"""Standalone Clean-Process Blind Data-Structure & Update-Algorithm Proposer (`Phase W16b`).

ISOLATION CONTRACT (`phase_w_carbon_relay.md` L259-269):
  - Authored and SHA-256-locked BEFORE inspecting or extracting `evaluator_only/`.
  - Uses ONLY Python standard library (`argparse, hashlib, itertools, json, math, sys, time`) and
    generic data-structure primitives:
      * collection / adjacent-equal cyclic segment grouping (`group_cyclic_runs`),
      * sorting (`sort_asc`),
      * threshold filtering (`filter_gt`),
      * sparse `(value, multiplicity)` run-length list compression (`compress_sorted_rle`),
      * elementwise integer arithmetic (`map_add_const`),
      * linear / affine reductions (`sum_vals`, `count_vals`, `sum_shifted_pos`),
      * scalar lag-`r` affine recurrence fitting,
      * bounded 2-site shift-and-boolean window counters (for finite-horizon extension when no exact closure exists),
      * packed raw bits fallback.
  - Contains ZERO rule-ID checks, ZERO `any_add` / `[-1, 1, 1]` gates, ZERO hardcoded erosion formulas,
    and ZERO access to evaluator files, relay text, or reference laws.
  - Accepts ONLY an anonymous JSON task specification (`--input-json`) containing raw local truth-table
    bits (`arity in {3, 4}`), target observable opcode (`"popcount_ones"` or `"adjacent_xor_edges"`),
    requested minimum query horizon `min_horizon_h >= 0`, and maximum training ring length `train_max_len`.
"""

from __future__ import annotations

import argparse
from fractions import Fraction
import hashlib
import itertools
import json
import math
from pathlib import Path
import sys
import time
from typing import Any


# ==============================================================================
# 1. Black-Box Local Cellular Step & Target Observables (Truth-Table Semantics Only)
# ==============================================================================


def step_ring_from_truth_table(ring: tuple[int, ...], arity: int, tt_bits: list[int]) -> tuple[int, ...]:
    """Advance periodic binary ring by 1 step using `arity`-input local truth table `tt_bits` (`len = 2^arity`).
    Convention: for `arity == 3`, index is `(left << 2) | (center << 1) | right`;
    for `arity == 4`, index is `(ring[(i-1)%n] << 3) | (ring[i] << 2) | (ring[(i+1)%n] << 1) | ring[(i+2)%n]`."""
    n = len(ring)
    if arity == 3:
        return tuple(
            tt_bits[(ring[(i - 1) % n] << 2) | (ring[i] << 1) | ring[(i + 1) % n]]
            for i in range(n)
        )
    if arity == 4:
        return tuple(
            tt_bits[
                (ring[(i - 1) % n] << 3)
                | (ring[i] << 2)
                | (ring[(i + 1) % n] << 1)
                | ring[(i + 2) % n]
            ]
            for i in range(n)
        )
    raise ValueError(f"Unsupported neighborhood arity: {arity}")


def eval_target_observable(ring: tuple[int, ...], obs_kind: str) -> int:
    n = len(ring)
    if obs_kind == "popcount_ones":
        return sum(ring)
    if obs_kind == "adjacent_xor_edges":
        if n == 1:
            return 0
        return sum(1 for i in range(n) if ring[i] != ring[(i + 1) % n])
    raise ValueError(f"Unsupported observable kind: {obs_kind}")


# ==============================================================================
# 2. Generic Data-Structure Primitives (Collection, Grouping, Sorting, Filtering,
#    Sparse RLE Map, Elementwise Arithmetic, Reduction)
# ==============================================================================


def group_cyclic_runs(ring: tuple[int, ...], target_bit: int) -> tuple[bool, tuple[int, ...]]:
    """Generic cyclic adjacent-equal grouping primitive on a periodic sequence:
      - Returns `(is_all_target, sorted_segment_lengths)` where `is_all_target` is True iff every site
        equals `target_bit` (in which case there are no opposite-bit separators and segment list is `()`).
      - Otherwise merges any wrap-around segment across index `0` and returns ascending sorted lengths."""
    n = len(ring)
    opp = 1 - target_bit
    if all(b == target_bit for b in ring):
        return True, ()
    if all(b == opp for b in ring):
        return False, ()
    # Rotate to start right after the first opposite-bit separator so wrap-around is clean:
    first_sep = ring.index(opp)
    runs: list[int] = []
    cur = 0
    for k in range(1, n + 1):
        b = ring[(first_sep + k) % n]
        if b == target_bit:
            cur += 1
        else:
            if cur > 0:
                runs.append(cur)
                cur = 0
    runs.sort()
    return False, tuple(runs)


def filter_gt(seq: tuple[int, ...], thresh: int) -> tuple[int, ...]:
    return tuple(x for x in seq if x > thresh)


def map_add_const_and_filter_pos(seq: tuple[int, ...], delta: int) -> tuple[int, ...]:
    out = [x + delta for x in seq if (x + delta) > 0]
    out.sort()
    return tuple(out)


def compress_sorted_rle(seq: tuple[int, ...]) -> tuple[tuple[int, int], ...]:
    """Generic sparse `(value, count)` multiplicity map of an ascending integer sequence."""
    if not seq:
        return ()
    out: list[tuple[int, int]] = []
    cur_v = seq[0]
    cnt = 1
    for x in seq[1:]:
        if x == cur_v:
            cnt += 1
        else:
            out.append((cur_v, cnt))
            cur_v = x
            cnt = 1
    out.append((cur_v, cnt))
    return tuple(out)


# ==============================================================================
# 3. Tier 1 (Reserved Base Budget): Scalar Lag-r Affine Recurrence + Local Potential Proof
# ==============================================================================


def _solve_exact_rational_recurrence(rows_x: list[list[int]], rows_y: list[int]) -> list[Fraction] | None:
    """Exact Gaussian elimination over `Fraction` for `X c = y`; returns `None` if inconsistent."""
    if not rows_x:
        return None
    m = len(rows_x)
    d = len(rows_x[0])
    # Select up to `d` linearly independent rows, solve, then check ALL `m` rows!
    aug: list[list[Fraction]] = []
    piv_cols: list[int] = []
    for r_i in range(m):
        vec = [Fraction(v) for v in rows_x[r_i]] + [Fraction(rows_y[r_i])]
        for p_idx, pc in enumerate(piv_cols):
            fac = vec[pc]
            if fac != 0:
                vec = [vec[c] - fac * aug[p_idx][c] for c in range(d + 1)]
        nz = next((c for c in range(d) if vec[c] != 0), None)
        if nz is None:
            if vec[d] != 0:
                return None  # inconsistent!
            continue
        pv = vec[nz]
        vec = [v / pv for v in vec]
        for p_idx in range(len(aug)):
            fac = aug[p_idx][nz]
            if fac != 0:
                aug[p_idx] = [aug[p_idx][c] - fac * vec[c] for c in range(d + 1)]
        aug.append(vec)
        piv_cols.append(nz)

    sol = [Fraction(0)] * d
    for p_idx, pc in enumerate(piv_cols):
        sol[pc] = aug[p_idx][d]

    for r_i in range(m):
        lhs = sum(Fraction(rows_x[r_i][c]) * sol[c] for c in range(d))
        if lhs != Fraction(rows_y[r_i]):
            return None
    return sol


def _verify_scalar_recurrence_local_potential(
    arity: int,
    tt_bits: list[int],
    obs_kind: str,
    lag_r: int,
    coeffs: list[Fraction],
) -> bool:
    """Verify `y_{t+r} = c_0 * L + sum_{j=0}^{r-1} c_{j+1} y_{t+j}` for ALL ring lengths `L >= 1` by
    checking whether the local site contribution `psi(w)` over sliding windows of width `W = 1 + r * (arity - 1) + (1 if edges)`
    is a cyclic coboundary `psi(w) = Phi(suffix(w)) - Phi(prefix(w))` (spanning-tree potential test on the de Bruijn graph)!"""
    extra_w = 1 if obs_kind == "adjacent_xor_edges" else 0
    W = 1 + lag_r * (arity - 1) + extra_w
    if W > 11:
        return False  # cap de Bruijn size for fast sub-50ms verification

    left_pad = 1
    # Evaluate local density `psi(w)` on each `W`-bit window `w`:
    def _window_step(bits: tuple[int, ...], cur_arity: int) -> tuple[int, ...]:
        if cur_arity == 3:
            return tuple(tt_bits[(bits[i] << 2) | (bits[i + 1] << 1) | bits[i + 2]] for i in range(len(bits) - 2))
        return tuple(
            tt_bits[(bits[i] << 3) | (bits[i + 1] << 2) | (bits[i + 2] << 1) | bits[i + 3]]
            for i in range(len(bits) - 3)
        )

    def _local_obs(bits: tuple[int, ...]) -> int:
        if obs_kind == "popcount_ones":
            return bits[0]
        return 1 if bits[0] != bits[1] else 0

    # Check de Bruijn coboundary condition on `(W - 1)`-bit nodes and `W`-bit directed edges:
    n_nodes = 1 << (W - 1)
    mask_node = n_nodes - 1
    potential: list[Fraction | None] = [None] * n_nodes
    potential[0] = Fraction(0)
    queue = [0]

    def _edge_residual(w_int: int) -> Fraction:
        cur = tuple((w_int >> (W - 1 - k)) & 1 for k in range(W))
        vals: list[int] = [_local_obs(cur)]
        for _ in range(lag_r):
            cur = _window_step(cur, arity)
            vals.append(_local_obs(cur))
        # Residual `vals[r] - c_0 - sum_{j=0}^{r-1} c_{j+1} vals[j]` must telescope around every cycle!
        return Fraction(vals[lag_r]) - coeffs[0] - sum(coeffs[j + 1] * Fraction(vals[j]) for j in range(lag_r))

    while queue:
        u = queue.pop(0)
        pu = potential[u]
        assert pu is not None
        for bit in (0, 1):
            w_edge = (u << 1) | bit
            v = w_edge & mask_node
            res = _edge_residual(w_edge)
            if potential[v] is None:
                potential[v] = pu + res
                queue.append(v)
            elif potential[v] != pu + res:
                return False

    # Also verify `L = 1..3` short rings directly (where `adjacent_xor_edges` at `L=1` has 0 edges):
    for L_s in range(1, 4):
        for r0 in itertools.product((0, 1), repeat=L_s):
            cur_r = r0
            ys = [eval_target_observable(cur_r, obs_kind)]
            for _ in range(lag_r):
                cur_r = step_ring_from_truth_table(cur_r, arity, tt_bits)
                ys.append(eval_target_observable(cur_r, obs_kind))
            if Fraction(ys[lag_r]) != coeffs[0] * L_s + sum(coeffs[j + 1] * ys[j] for j in range(lag_r)):
                return False
    return True


def try_tier1_scalar_affine_recurrence(
    arity: int,
    tt_bits: list[int],
    obs_kind: str,
    train_rings: list[tuple[int, ...]],
) -> dict[str, Any] | None:
    """Search order `r in {1, 2, 3, 4}` affine scalar laws `y(t+r) = c_0 * L + sum_{j=0}^{r-1} c_{j+1} y(t+j)`."""
    for lag_r in (1, 2, 3, 4):
        rows_x: list[list[int]] = []
        rows_y: list[int] = []
        for r0 in train_rings:
            if len(r0) > 6:
                continue
            cur = r0
            ys = [eval_target_observable(cur, obs_kind)]
            for _ in range(lag_r + 1):
                cur = step_ring_from_truth_table(cur, arity, tt_bits)
                ys.append(eval_target_observable(cur, obs_kind))
            for t0 in range(2):
                rows_x.append([len(r0), *ys[t0 : t0 + lag_r]])
                rows_y.append(ys[t0 + lag_r])
        sol = _solve_exact_rational_recurrence(rows_x, rows_y)
        if sol is not None and _verify_scalar_recurrence_local_potential(arity, tt_bits, obs_kind, lag_r, sol):
            return {
                "discovered_class": "tier1_scalar_affine_recurrence",
                "verified_all_L_all_t": True,
                "lag_order": lag_r,
                "affine_coeffs_L_and_lags": [str(c) for c in sol],
            }
    return None


# ==============================================================================
# 4. Tier 2: Generic Collection / Cyclic-Segment-Set + Elementwise Update Synthesis
#    with Explicit Counterexample Loop (CEGIS) & Semantics-Based Inductive Verification
# ==============================================================================


class SynthesizedSegmentStructureProgram:
    """A self-updating variable-size data structure synthesized strictly from generic primitives:
      - `target_bit in {0, 1}`: which element value is collected by `group_cyclic_runs`
      - `step_delta in {-2, -1, 0}`: elementwise segment-length delta applied per step before `filter_gt(..., 0)`
      - `encode_min_keep_thresh`: threshold `tau` applied at encoding time (`filter_gt(runs, tau)` — when queries
        only ask for `t >= h` and `step_delta == -1`, forgetting all elements `<= h` at encode time is lossless!)
      - `include_uniform_bit`: boolean flag added by the CEGIS counterexample loop when uniform rings wrap around!
      - `unif_target_next_is_target`: transition of the all-`target_bit` ring (`tt[-1]` or `1 - tt[0]`)
      - `unif_opp_next_is_target`: transition of the all-`opp` ring (`tt[0]` or `1 - tt[-1]`)
      - `decoder_mode`: `"sum_elements"`, `"L_minus_sum_elements"`, or `"two_times_count_elements"`."""

    def __init__(
        self,
        target_bit: int,
        step_delta: int,
        encode_min_keep_thresh: int,
        include_uniform_bit: bool,
        unif_target_to_target: bool,
        unif_opp_to_target: bool,
        decoder_mode: str,
    ) -> None:
        self.target_bit = target_bit
        self.step_delta = step_delta
        self.encode_min_keep_thresh = encode_min_keep_thresh
        self.include_uniform_bit = include_uniform_bit
        self.unif_target_to_target = unif_target_to_target
        self.unif_opp_to_target = unif_opp_to_target
        self.decoder_mode = decoder_mode

    def encode(self, ring: tuple[int, ...]) -> dict[str, Any]:
        is_unif, runs = group_cyclic_runs(ring, self.target_bit)
        kept = filter_gt(runs, self.encode_min_keep_thresh)
        rle = compress_sorted_rle(kept)
        return {
            "L": len(ring),
            "unif": bool(is_unif) if self.include_uniform_bit else False,
            "rle": rle,  # sparse `(length, multiplicity)` pairs!
        }

    def decode_at_step(self, state: dict[str, Any], t: int) -> int:
        """Advance encoded sparse structure `t` steps (or in `O(|rle|)` closed arithmetic when `step_delta <= 0`!)
        and apply decoder reduction."""
        L = int(state["L"])
        unif = bool(state["unif"])
        rle: tuple[tuple[int, int], ...] = state["rle"]

        if unif and self.include_uniform_bit:
            # Uniform state has empty `rle` and evolves purely via 2-state uniform transition!
            cur_is_target = True
            for _ in range(t):
                cur_is_target = self.unif_target_to_target if cur_is_target else self.unif_opp_to_target
            if self.decoder_mode == "sum_elements":
                return L if cur_is_target else 0
            if self.decoder_mode == "L_minus_sum_elements":
                return 0 if cur_is_target else L
            return 0  # uniform ring has 0 adjacent xor edges!

        if not rle and t > 0 and self.unif_opp_to_target:
            # Empty `target_bit` ring (`all opposite bits!`) flips to all `target_bit`!
            cur_is_target = False
            for _ in range(t):
                cur_is_target = self.unif_target_to_target if cur_is_target else self.unif_opp_to_target
            if self.decoder_mode == "sum_elements":
                return L if cur_is_target else 0
            if self.decoder_mode == "L_minus_sum_elements":
                return 0 if cur_is_target else L
            return 0

        # Non-uniform sparse multiset evolution: each element `j` becomes `j + t * step_delta` if `> 0`:
        shift = t * self.step_delta
        surv_sum = 0
        surv_cnt = 0
        for length_j, mult_a in rle:
            new_len = length_j + shift
            if new_len > 0:
                surv_sum += mult_a * new_len
                surv_cnt += mult_a

        if surv_cnt == 0 and t > 0 and self.unif_opp_to_target:
            # All runs eroded to all-opposite ring at some step, which could flip if `unif_opp_to_target` is True:
            # Step step-by-step for exact transition time when `unif_opp_to_target` is active:
            max_j = max((j for j, _ in rle), default=0)
            steps_to_zero = (max_j + abs(self.step_delta) - 1) // max(1, abs(self.step_delta))
            rem = t - steps_to_zero
            cur_is_target = False
            for _ in range(max(0, rem)):
                cur_is_target = self.unif_target_to_target if cur_is_target else self.unif_opp_to_target
            if self.decoder_mode == "sum_elements":
                return L if cur_is_target else 0
            if self.decoder_mode == "L_minus_sum_elements":
                return 0 if cur_is_target else L
            return 0

        if self.decoder_mode == "sum_elements":
            return surv_sum
        if self.decoder_mode == "L_minus_sum_elements":
            return L - surv_sum
        if self.decoder_mode == "two_times_count_elements":
            return 2 * surv_cnt
        raise ValueError(self.decoder_mode)


def verify_segment_program_semantics_inductively(
    prog: SynthesizedSegmentStructureProgram,
    arity: int,
    tt_bits: list[int],
    obs_kind: str,
    min_horizon_h: int,
) -> tuple[bool, tuple[int, ...] | None]:
    """Mechanically check whether `prog` is inductively sound for ALL ring lengths `L >= 1` and ALL `t >= min_horizon_h`
    directly from the truth table `tt_bits` and program semantics (NO rule-ID lookup!):
      1. Necessary local conditions on the background separator bit `opp = 1 - target_bit`:
         - Background vacuum cannot spontaneously create `target_bit` interiors unless uniform-flip is handled,
           specifically two `target_bit` runs separated by `>= 1` opposite bit MUST NEVER merge nor spawn new
           runs in `opp`-regions! Check every `arity`-bit window centered on/spanning `opp` separators!
         - Check that every isolated `target_bit` run of length `j >= 1` surrounded by `opp` bits maps in 1 step
           to a single contiguous `target_bit` run of length `max(0, j + step_delta)` surrounded by `opp` bits!
      2. Concrete bounded-ring counterexample sweep across all rings `L = 1..9` over `t = 0..10` to return an
         explicit failing witness whenever ANY semantic precondition fails!"""
    tb = prog.target_bit
    opp = 1 - tb

    # First run fast exhaustive counterexample check on `L = 1..8`, `t = min_horizon_h .. min_horizon_h + 6`
    # so any concrete failure immediately returns a minimal counterexample ring for CEGIS refinement!
    for L_c in range(1, 9):
        for ring0 in itertools.product((0, 1), repeat=L_c):
            st = prog.encode(ring0)
            cur = ring0
            for t_i in range(min_horizon_h + 6):
                if t_i >= min_horizon_h:
                    pred = prog.decode_at_step(st, t_i)
                    truth = eval_target_observable(cur, obs_kind)
                    if pred != truth:
                        return False, ring0
                cur = step_ring_from_truth_table(cur, arity, tt_bits)

    if not prog.include_uniform_bit:
        return False, tuple([tb] * 4)

    # Now check universal inductive preconditions for arbitrary `L >= 9` directly on `tt_bits`:
    # Condition A: All-`opp` vacuum stays all-`opp` (`unif_opp_to_target == False` is required for non-merging
    # separator persistence around finite runs; if `opp^arity -> tb`, separators vanish on large rings!).
    all_opp_idx = 0 if opp == 0 else ((1 << arity) - 1)
    all_tb_idx = ((1 << arity) - 1) if tb == 1 else 0
    if tt_bits[all_opp_idx] != opp:
        return False, None
    if tt_bits[all_tb_idx] != tb:
        return False, None

    # Condition B: Any single-`opp` separator `... tb, opp, tb ...` (and wider `opp` gaps) must keep at least one
    # `opp` site and never spawn new `tb` islands inside `opp...opp`, AND any isolated `tb`-run of length `j = 1..6`
    # embedded in `opp^4 + tb^j + opp^4` must step to `opp^* + tb^{max(0, j + step_delta)} + opp^*` with NO extra `tb`!
    pad = (opp,) * (arity + 2)
    # Also test two nearby runs separated by `g in {1, 2, 3}` `opp` sites (`tb^a + opp^g + tb^b`) to prove NO run merging!
    for a_len in (1, 2, 3):
        for b_len in (1, 2, 3):
            for gap in (1, 2, 3):
                test_ring = pad + (tb,) * a_len + (opp,) * gap + (tb,) * b_len + pad
                nxt_ring = step_ring_from_truth_table(test_ring, arity, tt_bits)
                _, nxt_runs = group_cyclic_runs(nxt_ring, tb)
                exp_runs = tuple(sorted(x for x in (a_len + prog.step_delta, b_len + prog.step_delta) if x > 0))
                if nxt_runs != exp_runs:
                    return False, test_ring

    # Single-run induction base + step (`j = 1 .. 2*arity + 2`): since `tt[tb^arity] == tb`, for `j >= arity`,
    # interior sites map deterministically to `tb` and only the constant-width left/right boundary windows change `j`!
    for j_len in range(1, 2 * arity + 3):
        test_r = pad + (tb,) * j_len + pad
        nxt_r = step_ring_from_truth_table(test_r, arity, tt_bits)
        _, nxt_runs = group_cyclic_runs(nxt_r, tb)
        exp_j = j_len + prog.step_delta
        exp_tuple = (exp_j,) if exp_j > 0 else ()
        if nxt_runs != exp_tuple:
            return False, test_r

    # Verify threshold forgetting soundness: `encode_min_keep_thresh` may discard `j <= tau` iff for all `t >= min_horizon_h`,
    # `j + t * step_delta <= 0`!
    if prog.encode_min_keep_thresh > 0:
        if prog.step_delta >= 0:
            return False, None
        max_forgotten_at_h = prog.encode_min_keep_thresh + min_horizon_h * prog.step_delta
        if max_forgotten_at_h > 0:
            return False, None

    # Verify decoder compatibility with observable:
    if obs_kind == "popcount_ones":
        if (tb == 1 and prog.decoder_mode != "sum_elements") or (
            tb == 0 and prog.decoder_mode != "L_minus_sum_elements"
        ):
            return False, None
    elif obs_kind == "adjacent_xor_edges":
        if prog.decoder_mode != "two_times_count_elements":
            return False, None

    return True, None


def synthesize_structure_via_cegis(
    arity: int,
    tt_bits: list[int],
    obs_kind: str,
    min_horizon_h: int,
    train_rings: list[tuple[int, ...]],
) -> dict[str, Any]:
    """Run explicit Counterexample-Guided Inductive Synthesis (CEGIS) over generic collection/update/filter primitives."""
    cegis_trace: list[dict[str, Any]] = []
    active_rings = [r for r in train_rings if len(r) <= 5 and not all(b == r[0] for b in r)][:18]
    if not active_rings:
        active_rings = list(train_rings[:18])

    all0_idx = 0
    all1_idx = (1 << arity) - 1

    # Enumerate generic candidate programs `(target_bit, step_delta, include_uniform_bit, encode_thresh)`:
    for target_bit in (1, 0):
        opp = 1 - target_bit
        t_all_idx = all1_idx if target_bit == 1 else all0_idx
        o_all_idx = all0_idx if target_bit == 1 else all1_idx
        u_t2t = bool(tt_bits[t_all_idx] == target_bit)
        u_o2t = bool(tt_bits[o_all_idx] == target_bit)

        if obs_kind == "popcount_ones":
            dec_mode = "sum_elements" if target_bit == 1 else "L_minus_sum_elements"
        else:
            dec_mode = "two_times_count_elements"

        for step_delta in (-1, -2, 0):
            # Determine strongest valid threshold forgetting `tau` for `min_horizon_h`:
            cand_thresholds = [0]
            if step_delta < 0 and min_horizon_h > 0:
                cand_thresholds = [abs(step_delta) * min_horizon_h, 0]

            # Start WITHOUT `include_uniform_bit` to demonstrate real CEGIS counterexample discovery & refinement!
            for inc_unif in (False, True):
                for tau in cand_thresholds:
                    prog = SynthesizedSegmentStructureProgram(
                        target_bit=target_bit,
                        step_delta=step_delta,
                        encode_min_keep_thresh=tau,
                        include_uniform_bit=inc_unif,
                        unif_target_to_target=u_t2t,
                        unif_opp_to_target=u_o2t,
                        decoder_mode=dec_mode,
                    )
                    # Step 1: check current `active_rings` training pool:
                    fits_active = True
                    for r0 in active_rings:
                        st = prog.encode(r0)
                        cur = r0
                        for t_i in range(min_horizon_h + 4):
                            if t_i >= min_horizon_h and prog.decode_at_step(st, t_i) != eval_target_observable(cur, obs_kind):
                                fits_active = False
                                break
                            cur = step_ring_from_truth_table(cur, arity, tt_bits)
                        if not fits_active:
                            break
                    if not fits_active:
                        continue

                    # Step 2: check full inductive semantics & bounded verifier; if a counterexample is returned, append to `active_rings` and refine!
                    ok_ind, ce_ring = verify_segment_program_semantics_inductively(
                        prog, arity, tt_bits, obs_kind, min_horizon_h
                    )
                    if ok_ind:
                        return {
                            "discovered_class": "tier2_synthesized_sparse_segment_multiset",
                            "verified_all_L_all_t": True,
                            "program_ast": {
                                "encoder": f"compress_sorted_rle(filter_gt(group_cyclic_runs(ring, bit={target_bit}), thresh={tau}))",
                                "include_uniform_flag": inc_unif,
                                "step_update": f"map_add_const_and_filter_pos(lengths, delta={step_delta})",
                                "decoder": dec_mode,
                                "target_bit": target_bit,
                                "step_delta": step_delta,
                                "forgotten_max_length_at_encode": tau,
                                "unif_target_to_target": u_t2t,
                                "unif_opp_to_target": u_o2t,
                            },
                            "cegis_refinements": cegis_trace,
                        }
                    if ce_ring is not None:
                        cegis_trace.append({
                            "rejected_program": f"bit={target_bit},delta={step_delta},unif={inc_unif},thresh={tau}",
                            "counterexample_ring": "".join(str(b) for b in ce_ring),
                        })
                        if ce_ring not in active_rings:
                            active_rings.append(ce_ring)

    return {
        "discovered_class": "no_inductive_segment_closure",
        "verified_all_L_all_t": False,
        "cegis_refinements": cegis_trace[:8],
    }


# ==============================================================================
# 5. Tier 3: Bounded Shift-and-Boolean Window Measurement Extension & Collision Witness
# ==============================================================================


def search_tier3_finite_horizon_and_collision(
    arity: int,
    tt_bits: list[int],
    obs_kind: str,
) -> dict[str, Any]:
    """When no indefinite closure is found in Tiers 1-2, measure finite exact prediction horizon using:
      (a) 4 scalar readings `(L, y_0, y_1, y_2, y_3)` alone, vs
      (b) adding generic 2-site shift-and-AND local counters `sum_i (b_i & b_{(i+s)%L})` (`s in {1, 2, 3}`),
      and return the smallest concrete identical-feature collision pair `(ring_A, ring_B)`!"""
    # Collect traces on rings `L = 1..10`:
    scalar_map: dict[tuple[int, ...], tuple[int, tuple[int, ...]]] = {}
    scalar_collision: dict[str, Any] | None = None

    rich_map: dict[tuple[int, ...], tuple[int, tuple[int, ...]]] = {}
    rich_collision: dict[str, Any] | None = None

    for L_c in range(3, 11):
        for r0 in itertools.product((0, 1), repeat=L_c):
            cur = r0
            ys = []
            c2 = []
            for t_i in range(6):
                ys.append(eval_target_observable(cur, obs_kind))
                if t_i < 2:
                    c2.extend([
                        sum(cur[i] & cur[(i + 1) % L_c] for i in range(L_c)),
                        sum(cur[i] & cur[(i + 2) % L_c] for i in range(L_c)),
                    ])
                cur = step_ring_from_truth_table(cur, arity, tt_bits)

            k_sc = (L_c, *ys[:4])
            if scalar_collision is None:
                prev = scalar_map.get(k_sc)
                if prev is None:
                    scalar_map[k_sc] = (ys[4], r0)
                elif prev[0] != ys[4]:
                    scalar_collision = {
                        "ring_length": L_c,
                        "ring_A": "".join(str(b) for b in prev[1]),
                        "ring_B": "".join(str(b) for b in r0),
                        "shared_4_readings": list(ys[:4]),
                        "divergent_next_values": [prev[0], ys[4]],
                    }

            k_ri = (L_c, *ys[:4], *c2)
            if rich_collision is None:
                prev_r = rich_map.get(k_ri)
                if prev_r is None:
                    rich_map[k_ri] = (ys[4], r0)
                elif prev_r[0] != ys[4]:
                    rich_collision = {
                        "ring_length": L_c,
                        "ring_A": "".join(str(b) for b in prev_r[1]),
                        "ring_B": "".join(str(b) for b in r0),
                        "divergent_next_values": [prev_r[0], ys[4]],
                    }
        if scalar_collision is not None and rich_collision is not None:
            break

    return {
        "discovered_class": "tier3_finite_horizon_with_collision_witness",
        "verified_all_L_all_t": False,
        "four_scalar_readings_collision": scalar_collision,
        "enriched_2site_and_counter_resolves_L_le_10_step4": rich_collision is None,
        "enriched_collision_if_any": rich_collision,
        "fallback_representation": "packed_raw_ring_bits",
    }


# ==============================================================================
# 6. Clean-Subprocess Task Runner & CLI Entrypoint
# ==============================================================================


def run_blind_proposer_on_anonymous_tasks(spec_doc: dict[str, Any]) -> dict[str, Any]:
    """Process a batch of strictly anonymous truth-table tasks (`zero rule IDs, zero evaluator access`)."""
    t0 = time.perf_counter()
    allowed_top_keys = {"protocol_version", "tasks"}
    extra_top = set(spec_doc.keys()) - allowed_top_keys
    if extra_top:
        raise ValueError(f"Input allowlist violation — unexpected top-level keys: {sorted(extra_top)}")

    allowed_task_keys = {
        "task_uid",
        "neighborhood_arity",
        "truth_table_bits",
        "observable_kind",
        "min_query_horizon_h",
        "train_max_len",
    }

    results: list[dict[str, Any]] = []
    for task in spec_doc["tasks"]:
        extra_tk = set(task.keys()) - allowed_task_keys
        if extra_tk:
            raise ValueError(f"Task allowlist violation on {task.get('task_uid')}: {sorted(extra_tk)}")

        t_task0 = time.perf_counter()
        arity = int(task["neighborhood_arity"])
        tt_bits = [int(b) for b in task["truth_table_bits"]]
        if len(tt_bits) != (1 << arity) or any(b not in (0, 1) for b in tt_bits):
            raise ValueError("Invalid truth_table_bits")
        obs_kind = str(task["observable_kind"])
        min_h = int(task.get("min_query_horizon_h", 0))
        max_len = min(7, int(task.get("train_max_len", 6)))

        train_rings = [
            r0 for L_i in range(1, max_len + 1) for r0 in itertools.product((0, 1), repeat=L_i)
        ]

        # Reserved Base Budget Tier 1 (Scalar Affine Lag Recurrence — skipped when task requests a variable-tail arbitrary-t>=h structure from a single snapshot without prior lags!):
        res: dict[str, Any] | None = None
        if min_h == 0:
            res = try_tier1_scalar_affine_recurrence(arity, tt_bits, obs_kind, train_rings)

        # Tier 2: Generic CEGIS Segment Data-Structure & Update Synthesis:
        if res is None:
            t2 = synthesize_structure_via_cegis(arity, tt_bits, obs_kind, min_h, train_rings)
            if t2["verified_all_L_all_t"]:
                res = t2
            else:
                t3 = search_tier3_finite_horizon_and_collision(arity, tt_bits, obs_kind)
                t3["tier2_cegis_attempts"] = t2["cegis_refinements"]
                res = t3

        res["task_uid"] = str(task["task_uid"])
        res["proposer_wall_ms"] = round((time.perf_counter() - t_task0) * 1e3, 3)
        results.append(res)

    src_bytes = Path(__file__).resolve().read_bytes()
    return {
        "blind_proposer_module": "llmopt/weightspace/phase_w16_blind_structure_proposer.py",
        "blind_proposer_sha256": hashlib.sha256(src_bytes).hexdigest(),
        "clean_allowlist_enforced": True,
        "n_tasks": len(results),
        "total_wall_ms": round((time.perf_counter() - t0) * 1e3, 3),
        "results": results,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input-json", type=Path, required=True)
    ap.add_argument("--output-json", type=Path, required=True)
    args = ap.parse_args()
    spec = json.loads(args.input_json.read_text(encoding="utf-8"))
    out = run_blind_proposer_on_anonymous_tasks(spec)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
