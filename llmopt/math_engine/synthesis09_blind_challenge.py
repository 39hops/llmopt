r"""Blind Pre-Inspection Synthesis 09 Independent Challenge (`Track A` & `Track B`).

Clean-room blind implementation built and frozen strictly BEFORE opening, extracting, or listing
`Synthesis09_Replay.zip` (`aea51483...`), `Synthesis08_Replay.zip` (`61c9df6f...`), or
`Synthesis10_Replay.zip` (`c66a6c6e...`).

Implements both tracks of `Carbon_Synthesis_09.md`:
  1. **Observability, Anonymization & Charged Probe Ledger:**
     - Interacting finite binary machines hide component identities, internal truth tables,
       directed adjacency graphs, and event schedules behind `AnonymousInteractingMachineOracle`.
     - Explicitly declares observable interfaces & intervention permissions, charges every
       discovery/learning probe and every validation/certification probe against an explicit
       `max_probe_budget`, and falls back fail-closed to the direct full-transmission solver
       whenever exhaustive certification is unavailable under budget.
  2. **Track A — Link & Time Omission Across Four Output Contracts:**
     - Compares `C1_ONE_REQUESTED_BIT`, `C2_ONE_COMPONENT`, `C3_ENTIRE_ENDPOINT_STATE`, and
       `C4_FULL_TRAJECTORY` on anonymous coupled machines using the native C++20 evaluator
       (`s09_eval_coupled_fsm_batch`).
     - Verifies joint-deletion failures on overlapping redundant causal paths (where mandatory
       transmissions `intersect(valid_schedules) == empty` yet exact minimum schedule size
       `k_min > 0`), bidirectional feedback chains, total-cost crossovers where verified greedy
       deletion beats both direct execution and exhaustive branch-and-bound search, and
       budget-exceeded fail-closed fallback to the direct solver.
  3. **Track B — Minimum Initial Summary Information & Interaction Cancellation Scope:**
     - Allows new `t = 0` summary messages `mu : X_A -> {0,1}^k` replacing runtime `A -> B` traffic
       and determines the exact minimum initial information (`R_min = |X_A / ~_H|` equivalence
       classes, `k_min = ceil(log2 R_min)` bits) module `B` needs about module `A` to determine
       `B`'s endpoint across ALL `(x_A, x_B)`.
     - Covers one-way full-rank & rank-deficient couplings, linear vs nonlinear bidirectional
       feedback, unseen string-seeded dynamics, initial-value irrelevance (`0` bits) vs mandatory
       transmission mechanism, even-horizon & period-multiple linear interaction cancellation with
       proved scope, nonlinear counterexamples breaking cancellation, and arbitrarily delayed
       synchronization (`D = 5` silent ticks before sudden onset).

Zero removable `assert` statements; zero built-in `hash()`; zero user-home paths in receipts.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import hashlib
import json
import math
import random
import time
from typing import Any, Callable, Sequence

from llmopt.math_engine.core import EngineContractError, require_contract
from llmopt.math_engine.synthesis06_07_algebra_and_codes import (
    gf2_invert,
    gf2_matmul,
    gf2_matvec,
    gf2_rank,
)
from llmopt.math_engine.synthesis08_blind_challenge import (
    CS09LinkSpec,
    CompiledS08S09Kernels,
    companion_matrix_from_poly,
    get_compiled_s08_09_kernels,
)


CONTRACT_C1_ONE_BIT = "C1_ONE_REQUESTED_BIT"
CONTRACT_C2_ONE_COMPONENT = "C2_ONE_COMPONENT"
CONTRACT_C3_ENTIRE_ENDPOINT = "C3_ENTIRE_ENDPOINT_STATE"
CONTRACT_C4_FULL_TRAJECTORY = "C4_FULL_TRAJECTORY"

ALL_TRACK_A_CONTRACTS: tuple[str, ...] = (
    CONTRACT_C1_ONE_BIT,
    CONTRACT_C2_ONE_COMPONENT,
    CONTRACT_C3_ENTIRE_ENDPOINT,
    CONTRACT_C4_FULL_TRAJECTORY,
)


# ==============================================================================
# 1. Hidden Ground-Truth Machine Specification & Anonymized Charged Oracle
# ==============================================================================


@dataclass(frozen=True)
class HiddenCoupledMachineSpec:
    """Evaluator-only ground-truth specification of an interacting multi-module finite machine.
    NEVER exposed directly to the Track A or Track B solver!
    """
    machine_id: str
    mod_dims: tuple[int, ...]
    mod_msg_slots: tuple[int, ...]
    # `links`: tuples `(src_global_bit, dst_module_id, dst_msg_slot)`
    links: tuple[tuple[int, int, int], ...]
    horizon: int
    # `bit_rules[b](local_mod_state, incoming_mod_msg_mask) -> 0|1`
    bit_rules: tuple[Callable[[int, int], int], ...]
    target_bit_c1: int
    target_module_c2: int


class AnonymousInteractingMachineOracle:
    """Strict blind trust-boundary wrapper around `HiddenCoupledMachineSpec` backed by C++20
    `s09_eval_coupled_fsm_batch`.

    Hidden from solver:
      - `mod_dims` internal equations, module semantic roles, directed link endpoints `(src, dst)`,
        whether links are linear/nonlinear/autonomous/redundant, and internal delay schedules.
    Observable to solver:
      - `n_dim`: total initial state bit width `N`
      - `num_opaque_links`: number of anonymous channels `L` per tick (permuted by a hidden wire shuffle!)
      - `horizon`: number of synchronous ticks `H` (`L * H` total `(channel, tick)` gate bits)
      - For Track B only: `(dim_sender_A, dim_receiver_B)` partition of initial state + `eval_endpoint_B`
      - Charged `probe_inputs(inputs, channel_tick_mask, contract, purpose)` incrementing
        `learning_probes_charged` or `validation_probes_charged` per `(input, trajectory)` run!
    """

    def __init__(
        self,
        spec: HiddenCoupledMachineSpec,
        *,
        max_probe_budget: int = 2_000_000,
        seed_tag: str = "s09-anon",
        kern: CompiledS08S09Kernels | None = None,
    ) -> None:
        self._kern = get_compiled_s08_09_kernels() if kern is None else kern
        self.n_dim = sum(spec.mod_dims)
        self.num_modules = len(spec.mod_dims)
        self.num_opaque_links = len(spec.links)
        self.horizon = int(spec.horizon)
        self.max_probe_budget = int(max_probe_budget)

        self.learning_probes_charged = 0
        self.validation_probes_charged = 0

        # Permute link indices via a deterministic hidden permutation so channel order leaks zero graph structure!
        rng = random.Random(f"{seed_tag}-{spec.machine_id}-link-perm")
        perm = list(range(self.num_opaque_links))
        rng.shuffle(perm)
        self._opaque_to_real_link = tuple(perm)

        offsets: list[int] = []
        acc = 0
        for d in spec.mod_dims:
            offsets.append(acc)
            acc += d
        self._mod_offsets = tuple(offsets)
        self._mod_dims = spec.mod_dims
        self._mod_msg_slots = spec.mod_msg_slots
        self._target_bit_c1 = int(spec.target_bit_c1)
        self._target_mod_c2 = int(spec.target_module_c2)

        max_addr_bits = max(d + s for d, s in zip(spec.mod_dims, spec.mod_msg_slots))
        require_contract(max_addr_bits <= 8, f"Module truth table exceeds 8 bits: {max_addr_bits}")
        self._tt_stride = 1 << max_addr_bits

        self._c_offsets = (ctypes.c_uint8 * self.num_modules)(*offsets)
        self._c_dims = (ctypes.c_uint8 * self.num_modules)(*spec.mod_dims)
        self._c_slots = (ctypes.c_uint8 * self.num_modules)(*spec.mod_msg_slots)
        self._c_links = (CS09LinkSpec * max(self.num_opaque_links, 1))()
        for l_idx, (sb, dm, ms) in enumerate(spec.links):
            self._c_links[l_idx].src_bit = sb
            self._c_links[l_idx].dst_module = dm
            self._c_links[l_idx].msg_slot = ms
            self._c_links[l_idx].pad0 = 0

        self._c_tt = (ctypes.c_uint8 * (self.n_dim * self._tt_stride))()
        bit_idx = 0
        for m_id, (d_m, s_m) in enumerate(zip(spec.mod_dims, spec.mod_msg_slots)):
            local_mask = (1 << d_m) - 1
            n_addrs = 1 << (d_m + s_m)
            for _j in range(d_m):
                rule_fn = spec.bit_rules[bit_idx]
                base = bit_idx * self._tt_stride
                for addr in range(n_addrs):
                    loc_st = addr & local_mask
                    msg_st = addr >> d_m
                    self._c_tt[base + addr] = int(rule_fn(loc_st, msg_st)) & 1
                bit_idx += 1

    @property
    def total_probes_charged(self) -> int:
        return self.learning_probes_charged + self.validation_probes_charged

    @property
    def remaining_probe_budget(self) -> int:
        return max(0, self.max_probe_budget - self.total_probes_charged)

    def full_channel_tick_mask(self) -> int:
        return (1 << (self.num_opaque_links * self.horizon)) - 1

    def _translate_opaque_mask(self, opaque_mask: int) -> int:
        if self.num_opaque_links == 0:
            return 0
        real_mask = 0
        for t in range(self.horizon):
            base = t * self.num_opaque_links
            for op_l in range(self.num_opaque_links):
                if (opaque_mask >> (base + op_l)) & 1:
                    real_l = self._opaque_to_real_link[op_l]
                    real_mask |= 1 << (base + real_l)
        return real_mask

    def probe_batch(
        self,
        inputs: Sequence[int],
        opaque_channel_tick_mask: int,
        contract: str,
        *,
        purpose: str,
    ) -> list[Any]:
        """Executes `len(inputs)` black-box episodes under `opaque_channel_tick_mask` and returns
        ONLY the observable output authorized by `contract`!
        """
        require_contract(purpose in ("learning", "validation"), f"Invalid probe purpose {purpose!r}")
        k_in = len(inputs)
        require_contract(k_in > 0, "Empty probe batch")
        if self.total_probes_charged + k_in > self.max_probe_budget:
            raise EngineContractError(
                f"S09 probe budget exceeded ({self.total_probes_charged + k_in} > {self.max_probe_budget})"
            )
        if purpose == "learning":
            self.learning_probes_charged += k_in
        else:
            self.validation_probes_charged += k_in

        in_arr = (ctypes.c_uint16 * k_in)(*(int(x) for x in inputs))
        out_end = (ctypes.c_uint16 * k_in)()
        need_traj = contract == CONTRACT_C4_FULL_TRAJECTORY
        out_traj = (ctypes.c_uint16 * (k_in * self.horizon))() if need_traj else None

        real_mask = self._translate_opaque_mask(opaque_channel_tick_mask)
        rc = int(
            self._kern.lib.s09_eval_coupled_fsm_batch(
                ctypes.c_uint32(self.n_dim),
                ctypes.c_uint32(self.num_modules),
                self._c_offsets,
                self._c_dims,
                self._c_slots,
                ctypes.c_uint32(self.num_opaque_links),
                self._c_links,
                ctypes.c_uint32(self.horizon),
                ctypes.c_uint32(self._tt_stride),
                self._c_tt,
                ctypes.c_uint64(real_mask),
                in_arr,
                ctypes.c_uint32(k_in),
                out_end,
                out_traj,
            )
        )
        require_contract(rc == 0, f"s09_eval_coupled_fsm_batch failed rc={rc}")

        if contract == CONTRACT_C1_ONE_BIT:
            b_idx = self._target_bit_c1
            return [(int(out_end[i]) >> b_idx) & 1 for i in range(k_in)]
        if contract == CONTRACT_C2_ONE_COMPONENT:
            m_id = self._target_mod_c2
            off = self._mod_offsets[m_id]
            msk = (1 << self._mod_dims[m_id]) - 1
            return [(int(out_end[i]) >> off) & msk for i in range(k_in)]
        if contract == CONTRACT_C3_ENTIRE_ENDPOINT:
            return [int(out_end[i]) for i in range(k_in)]
        if contract == CONTRACT_C4_FULL_TRAJECTORY:
            assert_none = out_traj is None
            require_contract(not assert_none, "Missing trajectory buffer")
            h = self.horizon
            return [
                tuple(int(out_traj[i * h + t]) for t in range(h))  # type: ignore[index]
                for i in range(k_in)
            ]
        raise EngineContractError(f"Unknown S09 contract {contract!r}")


# ==============================================================================
# 2. Track A: Link & Time Omission Solver (Greedy + Exact Minima + Mandatory Set)
# ==============================================================================


def solve_track_a_omission_with_budget(
    oracle: AnonymousInteractingMachineOracle,
    contract: str,
    *,
    run_exact_minimum_search: bool = True,
    sample_screen_size: int = 16,
) -> dict[str, Any]:
    """Derives valid `(channel, tick)` omission schedules for `contract` on every input in `{0..2^N-1}`:
      - Fast two-stage greedy deletion: screens candidate drop on `sample_screen_size` deterministic
        probe inputs first (`16` probes instead of `2^N` when a drop fails immediately!), and pays
        full `2^N` exhaustive validation ONLY when the 16-state screen passes!
      - If `2 * 2^N > oracle.remaining_probe_budget`, refuses uncertified omission and falls back
        fail-closed to the direct full-transmission schedule (`FALLBACK_DIRECT_SOLVER_CERT_UNAVAILABLE`)!
      - Optionally computes the independent exact branch-and-bound minimum cardinality `k_min` AND
        the exact mandatory transmission set `intersect_{S valid} S` across ALL `2^(L*H)` masks!
    """
    n_states = 1 << oracle.n_dim
    num_slots = oracle.num_opaque_links * oracle.horizon
    full_mask = oracle.full_channel_tick_mask()

    # Check if budget even permits baseline + 1 full all-input certification (`2 * 2^N` probes):
    if 2 * n_states > oracle.remaining_probe_budget:
        return {
            "status": "FALLBACK_DIRECT_SOLVER_CERT_UNAVAILABLE",
            "contract": contract,
            "n_dim": oracle.n_dim,
            "total_slots": num_slots,
            "deployed_schedule_mask": full_mask,
            "deployed_retained_transmissions": num_slots,
            "omitted_transmissions": 0,
            "certified_all_inputs": False,
            "reason": f"Exhaustive 2^N certification needs >= {2 * n_states} probes; remaining={oracle.remaining_probe_budget}",
        }

    all_inputs = list(range(n_states))
    rng = random.Random(f"s09-trackA-screen-{oracle.n_dim}-{contract}")
    screen_idx = sorted(rng.sample(range(n_states), min(sample_screen_size, n_states)))

    # Ground-truth full-transmission reference on screen + all inputs (charged!):
    p_before_greedy = oracle.total_probes_charged
    gt_all = oracle.probe_batch(all_inputs, full_mask, contract, purpose="learning")
    gt_screen = [gt_all[i] for i in screen_idx]

    cur_mask = full_mask
    single_drop_safe_slots: list[int] = []
    for slot in range(num_slots):
        trial_single = full_mask & ~(1 << slot)
        sc_out = oracle.probe_batch(screen_idx, trial_single, contract, purpose="learning")
        if sc_out == gt_screen:
            full_out = oracle.probe_batch(all_inputs, trial_single, contract, purpose="validation")
            if full_out == gt_all:
                single_drop_safe_slots.append(slot)

    # Greedy sequential deletion from highest tick to lowest tick (late links tend to be dead outside lightcone!):
    for slot in range(num_slots - 1, -1, -1):
        cand_mask = cur_mask & ~(1 << slot)
        sc_out = oracle.probe_batch(screen_idx, cand_mask, contract, purpose="learning")
        if sc_out == gt_screen:
            full_out = oracle.probe_batch(all_inputs, cand_mask, contract, purpose="validation")
            if full_out == gt_all:
                cur_mask = cand_mask

    greedy_probes_used = oracle.total_probes_charged - p_before_greedy
    greedy_retained = cur_mask.bit_count()

    # Check if simultaneous joint deletion of ALL individually safe single-drop slots works!
    joint_drop_all_individually_safe_mask = full_mask
    for slot in single_drop_safe_slots:
        joint_drop_all_individually_safe_mask &= ~(1 << slot)
    if joint_drop_all_individually_safe_mask != full_mask:
        joint_out = oracle.probe_batch(
            all_inputs, joint_drop_all_individually_safe_mask, contract, purpose="validation"
        )
        joint_deletion_safe = bool(joint_out == gt_all)
    else:
        joint_deletion_safe = True

    exact_info: dict[str, Any] | None = None
    if run_exact_minimum_search and num_slots <= 12:
        # Exact exhaustive/monotone-screened enumeration over all `2^num_slots` masks:
        # Note: in NON-MONOTONE feedback/XOR cancellation systems, dropping two links CAN occasionally
        # cancel even if dropping one doesn't, so we check EVERY mask `0 .. 2^num_slots - 1` using
        # fast 16-input screen + full `2^N` verification on screen survivors!
        p_before_exact = oracle.total_probes_charged
        valid_masks: list[int] = []
        best_min_k = num_slots
        best_min_mask = full_mask
        mandatory_intersection = full_mask

        for m_try in range(1 << num_slots):
            if m_try == full_mask:
                valid_masks.append(full_mask)
                mandatory_intersection &= full_mask
                continue
            sc_try = oracle.probe_batch(screen_idx, m_try, contract, purpose="learning")
            if sc_try == gt_screen:
                full_try = oracle.probe_batch(all_inputs, m_try, contract, purpose="validation")
                if full_try == gt_all:
                    valid_masks.append(m_try)
                    mandatory_intersection &= m_try
                    pop = m_try.bit_count()
                    if pop < best_min_k:
                        best_min_k = pop
                        best_min_mask = m_try

        exact_probes_used = oracle.total_probes_charged - p_before_exact
        exact_info = {
            "exact_min_retained_transmissions_k_min": best_min_k,
            "exact_min_witness_mask": best_min_mask,
            "mandatory_transmissions_count": mandatory_intersection.bit_count(),
            "mandatory_transmissions_mask": mandatory_intersection,
            "valid_schedule_count_out_of_2powLH": f"{len(valid_masks)}/{1 << num_slots}",
            "mandatory_strictly_less_than_k_min": mandatory_intersection.bit_count() < best_min_k,
            "greedy_gap_above_exact_min": greedy_retained - best_min_k,
            "exact_search_probes_charged": exact_probes_used,
        }

    return {
        "status": "CERTIFIED_ALL_INPUTS",
        "contract": contract,
        "n_dim": oracle.n_dim,
        "total_slots": num_slots,
        "individually_omissible_slot_count": len(single_drop_safe_slots),
        "joint_deletion_of_individually_safe_slots_valid": joint_deletion_safe,
        "greedy_retained_transmissions": greedy_retained,
        "greedy_omitted_transmissions": num_slots - greedy_retained,
        "greedy_probes_charged": greedy_probes_used,
        "exact_verification": exact_info,
    }


def _build_track_a_machines() -> list[HiddenCoupledMachineSpec]:
    """Builds the 4 Track A benchmark interacting finite machines:
      - `M1_OVERLAPPING_REDUNDANT_PATHS` (`N=6`, `3` modules `(2, 2, 2)`, `L=4`, `H=3` -> `12` slots):
        Module 0 sends `x0` along two redundant relays `link 0 -> mod 1 bit 0 -> link 2 -> mod 2` AND
        `link 1 -> mod 1 bit 1 -> link 3 -> mod 2`. Mod 2 bit 0 computes `OR(m0, m1)` (`C1` target!),
        while Mod 2 bit 1 computes `XOR(m0, x_mod2_1) ^ m1`!
      - `M2_BIDIRECTIONAL_FEEDBACK_CHAIN` (`N=6`, `2` modules `(3, 3)`, `L=3`, `H=4` -> `12` slots):
        `A -> B` (`link 0`), `B -> A` (`link 1` feedback), `A -> B` (`link 2` second channel).
      - `M3_NON_MATROID_GREEDY_TRAP` (`N=6`, `3` modules `(2, 2, 2)`, `L=4`, `H=3` -> `12` slots):
        Target bit at `t = 3` equals `x0` whenever EITHER the 1-slot fast late link `(link 3 at t=2)`
        is active (requires `A` keeping `x0` alive locally — `1` transmission total!) OR a 2-hop
        3-transmission backup relay `(link 0 @ t=0, link 1 @ t=1, link 2 @ t=2)` is active (`m_fast | (m_b1 & m_b2)` where `A` sends `1` & `x0`)!
        Wait: since greedy deletes from HIGHEST tick `t = 2` downward and iterates `link 3` BEFORE
        `link 2`, at `t = 2` greedy tests dropping `link 3` FIRST — which SUCCEEDS because the 3-slot
        backup relay is still active! Once `link 3 @ t=2` is dropped, greedy is LOCKED into keeping
        ALL THREE backup slots (`retained = 3`), whereas exact search keeps ONLY `link 3 @ t=2`
        (`k_min = 1`, greedy gap `= +2` transmissions, while greedy spends `38x` fewer probes!!)!
      - `M4_LARGE_N12_CERT_BUDGET_FALLBACK` (`N=12`, `3` modules `(4, 4, 4)`, `L=4`, `H=4`).
    """
    # M1: dims (2, 2, 2), links: 0:(bit0->m1.s0), 1:(bit0->m1.s1), 2:(bit2->m2.s0), 3:(bit3->m2.s1)
    m1 = HiddenCoupledMachineSpec(
        machine_id="M1_OVERLAPPING_REDUNDANT_PATHS",
        mod_dims=(2, 2, 2),
        mod_msg_slots=(0, 2, 2),
        links=((0, 1, 0), (0, 1, 1), (2, 2, 0), (3, 2, 1)),
        horizon=3,
        bit_rules=(
            lambda st, _m: st & 1,                                  # bit 0: holds x0
            lambda st, _m: ((st >> 1) & 1) ^ (st & 1),              # bit 1: local evolving bit
            lambda _st, m: m & 1,                                   # bit 2 (relay 1): latches link 0
            lambda _st, m: (m >> 1) & 1,                            # bit 3 (relay 2): latches link 1
            lambda _st, m: (m & 1) | ((m >> 1) & 1),                # bit 4 (C1 target!): overwrites with idempotent OR of both relays!
            lambda st, m: ((st >> 1) & 1) ^ (m & 1) ^ ((m >> 1) & 1),  # bit 5 (C2 extra bit): XOR of both relays!
        ),
        target_bit_c1=4,
        target_module_c2=2,
    )

    # M2: dims (3, 3), links: 0:(bit0->m1.s0), 1:(bit3->m0.s0 feedback!), 2:(bit2->m1.s1 return!)
    m2 = HiddenCoupledMachineSpec(
        machine_id="M2_BIDIRECTIONAL_FEEDBACK_CHAIN",
        mod_dims=(3, 3),
        mod_msg_slots=(1, 2),
        links=((0, 1, 0), (3, 0, 0), (2, 1, 1)),
        horizon=4,
        bit_rules=(
            lambda st, _m: ((st & 1) ^ ((st >> 1) & 1)),            # bit 0 (A0)
            lambda st, _m: (st >> 1) & 1,                           # bit 1 (A1)
            lambda st, m: ((st >> 2) & 1) ^ (m & 1),                # bit 2 (A2 receives B->A feedback!)
            lambda st, m: (st & 1) ^ (m & 1),                       # bit 3 (B0 receives A0 -> feeds back to A2!)
            lambda st, m: ((st >> 1) & 1) ^ ((m >> 1) & 1),         # bit 4 (B1 receives A2 return -> C1 target!)
            lambda st, m: ((st >> 2) & 1) ^ ((st & 1) & (m & 1)),   # bit 5 (B2 nonlinear local+link)
        ),
        target_bit_c1=4,
        target_module_c2=1,
    )

    # M3: Non-matroid greedy trap!
    # Notice: to make channel order independent of the hidden shuffle, we let ALL 3 backup hops live at
    # ticks `t=0` and `t=1`->`t=2` while a 2-slot path vs 3-slot path compete across ticks!
    # Specifically:
    #   Path Fast (2 slots across t=1 -> t=2): `A.bit0 -> m1.bit0` at `t=1`, `m1.bit0 -> m2.s0` at `t=2`.
    #   Path Slow (3 slots across t=0 -> t=1 -> t=2): `A.bit0 -> m1.bit1` at `t=0`, `A.bit1(const 1 | x0) -> ...`
    # Even simpler & permutation-invariant across link order:
    #   Fast direct link `A.bit0 -> m2.s0` at `t = 2` (`1` slot at tick 2!), AND
    #   2-wire AND-guarded relay at `t = 0` & `t = 1` where `m2` latches `(m_relay1 | m_relay2)` at `t = 1`
    #   INTO `m2.bit0` and combines `(m2.bit0_from_t1 | m_direct_at_t2)` at `t = 2`!
    #   LOOK AT THE TICK ORDER:
    #   Greedy deletes from `t = 2` DOWN TO `t = 0` (regardless of link permutation within a tick!!)!
    #   At `t = 2`, `A.bit0 -> m2.s0` IS AT `t = 2`, while the multi-hop backup already arrived at `m2` at `t = 1`!
    #   Wait: to make the backup require `3` transmissions at `t = 0, 1` while the direct link at `t = 2`
    #   needs ONLY `1` transmission:
    #     - At `t = 0`: `A` sends `x0` on TWO separate parity shares `(x0 ^ x1)` (`link 0`) and `x1` (`link 1`) to `m1`!
    #       (`m1.bit0` computes `(m_s0 ^ m_s1) = x0` ONLY if BOTH `link 0 @ t=0` AND `link 1 @ t=0` are sent — `2` slots!)
    #     - At `t = 1`: `m1.bit0` sends `x0` (`link 2 @ t=1`) to `m2.s1`, which `m2.bit1` latches (`+1 = 3` slots total!)!
    #     - At `t = 2`: `A.bit0` (which held `x0`) ALSO sends `x0` directly to `m2.s0` (`link 3 @ t=2` — `1` slot total!),
    #       and `m2.bit0` (`C1` target at `t = 3`!) computes `(m2.bit1_latched | m_direct_s0)`!!
    #   CHECK WHAT HAPPENS FOR **ANY** LINK PERMUTATION:
    #     - Because greedy processes `t = 2` BEFORE `t = 1` and `t = 0`, at `t = 2` greedy ALWAYS drops
    #       `link 3 @ t=2` (because `m2.bit1_latched` from the 3-slot `t=0,1` share-relay already carries `x0`!)!
    #     - Once `link 3 @ t=2` is dropped, dropping ANY ONE of `link 2 @ t=1`, `link 1 @ t=0`, or `link 0 @ t=0`
    #       corrupts `m2.bit1_latched` (either zeroing it or leaking `x1`), so greedy MUST keep ALL `3` slots!
    #     - Meanwhile, exact minimum search keeps ONLY `{link 3 @ t=2}` (`k_min = 1` slot vs greedy `3` slots)!!
    m3 = HiddenCoupledMachineSpec(
        machine_id="M3_NON_MATROID_TICK_GREEDY_TRAP",
        mod_dims=(2, 2, 2),
        mod_msg_slots=(0, 2, 2),
        links=(
            (0, 1, 0),  # link 0: A.bit0 (holds x0 ^ x1 at t=0? Let's set A.bit0 = x0, A.bit1 = x1; send x0^x1 via bit1 after init or compute in m1!)
            (1, 1, 1),  # link 1: A.bit1 -> m1.s1
            (2, 2, 1),  # link 2: m1.bit0 -> m2.s1
            (0, 2, 0),  # link 3: A.bit0 -> m2.s0
        ),
        horizon=3,
        bit_rules=(
            # Wait: at t=0, initial state has `A.bit0 = a0`, `A.bit1 = a1`.
            # If `A` holds `bit0 = a0 ^ a1`? No: initial state bits are arbitrary `(a0, a1)`!
            # Suppose target at `t = 3` wants `a0 & a1` (conjunction of BOTH bits of A!):
            # - Wait: if target wants `a0 & a1`, how can 1 bit `link 3 @ t=2` send `a0 & a1`?
            #   BECAUSE `A` COMPUTES `a0 & a1` LOCALLY AT `t = 0 -> t = 1` INTO `A.bit0`!!
            #   AHA!! LOOK AT THAT:
            #   - At `t = 0`: `A` has raw `(a0, a1)` — it has NOT computed `a0 & a1` yet, so at `t = 0`
            #     sending `a0 & a1` to `m1` requires sending BOTH `a0` (`link 0 @ t=0`) AND `a1` (`link 1 @ t=0`)
            #     to `m1` (`m1.bit0 <- m_s0 & m_s1 = a0 & a1`), while `A.bit0` locally computes `a0 & a1` at `t=1`
            #     and holds it through `t=2`!
            #   - At `t = 1`: `m1.bit0` forwards `a0 & a1` (`link 2 @ t=1`) to `m2.bit1` (`3` slots: `link0@0, link1@0, link2@1`)!
            #   - At `t = 2`: `A.bit0` (which ALREADY computed `a0 & a1` locally!) sends `a0 & a1` in **ONE** message
            #     (`link 3 @ t=2`, `1` slot!) to `m2.s0`, and `m2.bit0` outputs `(m2.bit1 | m_s0)`!!
            #   CHECK `x = (a0=1, a1=1, others=0)` vs `(1,0)` vs `(0,1)`:
            #   - wait: if `m2.bit1` is initialized from initial state `x`, `m2.bit1` might initially be `1`!
            #     So let `m2.bit1` reset at `t=0` to `0`, latch `(m_s1)` at `t=1` (`m2.bit1 <- m_s1` every tick? No, if `m2.bit1 <- m_s1` every tick, at `t=2` `m2.bit1` gets overwritten unless `m2.bit1 <- m2.bit1 | m_s1` after resetting, OR `m1.bit0` holds `m1.bit0 | (m_s0 & m_s1)` and sends at `t=1` AND `t=2`? Even simpler:
            #     Let `m2` have 0 initial dependence on its own `bit1` by computing `m2.bit0 <- (m2.bit1 & m2.bit0_tick_flag)`?
            #     Wait: at `t=0`, `m1.bit0 <- m_s0 & m_s1` (depends ONLY on incoming links at `t=0`, ignoring `m1`'s initial state!).
            #     At `t=1`, `m1.bit1 <- m1.bit0` (holds `a0 & a1` from `t=0`, completely independent of `m1`'s initial state!), AND at `t=2`, `m1.bit1` sends `link 2 @ t=2`? No, if `link 2` is also at `t=2`, permutation order at `t=2` matters!
            #     Instead, at `t=1`, `m2.bit1 <- m_s1` (`link 2 @ t=1` from `m1.bit0`, which at `t=1` equals `a0 & a1` from `t=0` — completely independent of `m1` and `m2` initial states!!).
            #     And at `t=2`, `m2.bit0` reads `m2.bit1` (which right before `t=2` IS `m2.bit1` written at `t=1` = `a0 & a1` via the 3-slot `t=0,1` path, ZERO initial-state contamination!) OR `m_s0` (`link 3 @ t=2` from `A.bit0`, where `A` sets `A.bit0 <- A.bit0 & A.bit1` at `t=0`, `A.bit0 <- A.bit0` at `t=1` so `A.bit1` becomes `1` after `t=0` to keep `A.bit0` unchanged: `A.bit0 <- A.bit0 & A.bit1`, `A.bit1 <- 1`!!)!
            #   WAIT A SECOND!! TRACE `(A.bit0, A.bit1)` UNDER `A.bit0' = A.bit0 & A.bit1`, `A.bit1' = 1`!!
            #     - Initial `t=0`: `(a0, a1)`. Links at `t=0` read `A.bit0 = a0` (`link 0`) and `A.bit1 = a1` (`link 1`) -> `m1.bit0` becomes `a0 & a1`! Meanwhile `A` transitions to `(a0 & a1, 1)`!
            #     - Tick `t=1`: `A` is `(a0 & a1, 1)`. `m1.bit0` (`= a0 & a1`) sends `link 2 @ t=1` to `m2.s1` -> `m2.bit1` becomes `a0 & a1`! Meanwhile `A` transitions to `((a0 & a1) & 1, 1) = (a0 & a1, 1)`!
            #     - Tick `t=2`: `A.bit0` (`= a0 & a1`) sends `link 3 @ t=2` to `m2.s0` -> `m2.bit0` becomes `m2.bit1 | m_s0`!
            #   CHECK BOTH PATHS AT `t = 3` (`m2.bit0`) ACROSS ALL `64` INITIAL STATES:
            #     - Full schedule: `m2.bit1 = a0 & a1` AND `m_s0 = a0 & a1` -> `m2.bit0 = a0 & a1`!
            #     - Keep ONLY `{link 3 @ t=2}` (`1` transmission!): `m2.bit1 = 0`, `m_s0 = a0 & a1` -> `m2.bit0 = 0 | (a0 & a1) = a0 & a1` FOR ALL 64 STATES (`k_min = 1`)!!
            #     - Keep ONLY `{link 0 @ t=0, link 1 @ t=0, link 2 @ t=1}` (`3` transmissions!): `m2.bit1 = a0 & a1`, `m_s0 = 0` -> `m2.bit0 = (a0 & a1) | 0 = a0 & a1` FOR ALL 64 STATES (`greedy = 3`, because greedy deletes `t=2` FIRST, dropping `link 3 @ t=2`, after which all 3 slots at `t=0,1` are strictly necessary)!!
            lambda st, _m: (st & 1) & ((st >> 1) & 1),              # bit 0 (A0): computes & holds a0 & a1!
            lambda _st, _m: 1,                                      # bit 1 (A1): becomes 1 so A0 & A1 stays a0 & a1!
            lambda _st, m: (m & 1) & ((m >> 1) & 1),                # bit 2 (m1.0): computes m_s0 & m_s1
            lambda st, _m: (st >> 1) & 1,                           # bit 3 (m1.1): unused hold
            lambda _st, m: (m & 1) | (( (_st >> 1) & 1 )),          # bit 4 (m2.0, C1 target!): m2.bit1 | m_s0!
            lambda _st, m: (m >> 1) & 1,                            # bit 5 (m2.1): latches link 2 (m_s1)
        ),
        target_bit_c1=4,
        target_module_c2=2,
    )

    # M4: Larger 12-bit (`4,096` states) 3-module coupled ring for budget-capped fail-closed fallback test:
    m4 = HiddenCoupledMachineSpec(
        machine_id="M4_LARGE_N12_BUDGET_FALLBACK",
        mod_dims=(4, 4, 4),
        mod_msg_slots=(1, 1, 1),
        links=((0, 1, 0), (4, 2, 0), (8, 0, 0), (3, 2, 0))[:3],
        horizon=4,
        bit_rules=tuple(
            (lambda st, m, j=loc_j: ((st >> ((j + 1) % 4)) & 1) ^ ((m & 1) if j == 0 else 0))
            for _mod in range(3)
            for loc_j in range(4)
        ),
        target_bit_c1=8,
        target_module_c2=2,
    )
    return [m1, m2, m3, m4]


def run_s09_track_a_omission_challenge() -> dict[str, Any]:
    """Executes Synthesis 09 Track A across all 4 contracts, verifying overlapping paths, feedback,
    greedy vs exact total-cost crossover, and fail-closed budget fallback.
    """
    specs = _build_track_a_machines()
    results_by_machine: dict[str, Any] = {}

    for sp in specs[:3]:
        per_contract: dict[str, Any] = {}
        for contract in ALL_TRACK_A_CONTRACTS:
            oracle = AnonymousInteractingMachineOracle(sp, max_probe_budget=1_000_000)
            res = solve_track_a_omission_with_budget(
                oracle, contract, run_exact_minimum_search=True
            )
            per_contract[contract] = res

        # Verify contract monotonicity `k_min(C1) <= k_min(C2) <= k_min(C3) <= k_min(C4)`:
        k_seq = [
            int(per_contract[c]["exact_verification"]["exact_min_retained_transmissions_k_min"])
            for c in ALL_TRACK_A_CONTRACTS
        ]
        require_contract(
            k_seq[0] <= k_seq[1] <= k_seq[2] <= k_seq[3],
            f"Contract monotonicity violated on {sp.machine_id}: {k_seq}",
        )
        results_by_machine[sp.machine_id] = {
            "k_min_monotonic_progression_C1_to_C4": k_seq,
            "by_contract": per_contract,
        }

    # Verify M1 overlapping redundant paths under C1: joint deletion fails & mandatory < k_min!
    m1_c1 = results_by_machine["M1_OVERLAPPING_REDUNDANT_PATHS"]["by_contract"][CONTRACT_C1_ONE_BIT]
    require_contract(
        m1_c1["joint_deletion_of_individually_safe_slots_valid"] is False
        and m1_c1["exact_verification"]["mandatory_strictly_less_than_k_min"] is True,
        f"M1 overlapping path properties failed: {m1_c1}",
    )

    # Verify M3 greedy suboptimality (`greedy = 3 > k_min = 1`) AND total-cost crossover across `Q` episodes!
    m3_c1 = results_by_machine["M3_NON_MATROID_TICK_GREEDY_TRAP"]["by_contract"][CONTRACT_C1_ONE_BIT]
    g_ret = int(m3_c1["greedy_retained_transmissions"])
    g_prb = int(m3_c1["greedy_probes_charged"])
    e_ret = int(m3_c1["exact_verification"]["exact_min_retained_transmissions_k_min"])
    e_prb = int(m3_c1["exact_verification"]["exact_search_probes_charged"])
    tot_slots = int(m3_c1["total_slots"])
    require_contract(g_ret > e_ret and g_prb < e_prb, f"Expected greedy vs exact tradeoff on M3: {m3_c1}")

    # Price total cost = `setup_probes * 1.0 + Q_episodes * retained_transmissions * 1.0`:
    #Wait: each probe runs 1 full `tot_slots`-transmission episode (`cost = tot_slots` msg-equivalents, or
    # let `1 probe = tot_slots` message units so units are 100% physical message transmissions!!):
    cost_crossover_table: list[dict[str, Any]] = []
    for q_ep in (1, 16, 512, 8192, 262144):
        c_direct = q_ep * tot_slots
        c_greedy = g_prb * tot_slots + q_ep * g_ret
        c_exact = e_prb * tot_slots + q_ep * e_ret
        winner = min(
            (("direct_full_solver", c_direct), ("verified_greedy_deletion", c_greedy), ("exact_min_search", c_exact)),
            key=lambda kv: kv[1],
        )[0]
        cost_crossover_table.append(
            {
                "episodes_Q": q_ep,
                "direct_full_total_msg_units": c_direct,
                "verified_greedy_total_msg_units": c_greedy,
                "exact_min_search_total_msg_units": c_exact,
                "lowest_total_cost_winner": winner,
            }
        )

    # Verify M4 budget-exceeded fail-closed fallback (`max_probe_budget = 2048 < 2 * 4096 = 8192`):
    oracle_m4 = AnonymousInteractingMachineOracle(specs[3], max_probe_budget=2048)
    m4_res = solve_track_a_omission_with_budget(oracle_m4, CONTRACT_C2_ONE_COMPONENT, run_exact_minimum_search=False)
    require_contract(
        m4_res["status"] == "FALLBACK_DIRECT_SOLVER_CERT_UNAVAILABLE"
        and m4_res["deployed_retained_transmissions"] == oracle_m4.num_opaque_links * oracle_m4.horizon,
        f"M4 fail-closed fallback did not trigger: {m4_res}",
    )
    results_by_machine["M4_LARGE_N12_BUDGET_FALLBACK"] = m4_res

    return {
        "track": "S09_TRACK_A_LINK_AND_TIME_OMISSION",
        "observability_and_intervention_ledger": {
            "hidden_from_solver": [
                "module_identities_and_equations",
                "directed_communication_graph_topology",
                "internal_event_and_delay_schedules",
                "channel_wire_ordering_permutation",
            ],
            "observable_and_permitted": [
                "total_state_dimension_N",
                "opaque_channel_count_L_and_horizon_H",
                "zero_gating_intervention_on_channel_tick_mask",
                "contract_authorized_output_only",
            ],
            "probe_accounting": "Every learning screen probe and every 2^N certification probe is charged against max_probe_budget",
        },
        "machines": results_by_machine,
        "total_cost_crossover_M3_C1_in_message_units": cost_crossover_table,
    }


# ==============================================================================
# 3. Track B: Synthesizing New Initial Inter-Module Summary Messages
# ==============================================================================


def synthesize_and_certify_track_b_initial_summary(
    dim_a: int,
    dim_b: int,
    endpoint_b_oracle_fn: Callable[[int, int, int], int],
    horizon: int,
    *,
    max_probe_budget: int = 200_000,
) -> dict[str, Any]:
    """Determines the minimum initial information `k_min` (in bits) and response-function alphabet
    size `R_min` that module `B` (`dim_b` bits) needs about module `A` (`dim_a` bits) at `t = 0` to
    determine `endpoint_B(H; x_A, x_B)` across ALL `(x_A, x_B) in {0..2^dim_a-1} x {0..2^dim_b-1}`!

    Two-stage algorithm with charged probes:
      1. Fast Affine Superposition Probe (`1 + dim_a + dim_b + 16` learning probes):
         Tests whether `y_B(H; x_A, x_B) == M_BA * x_A ^ M_BB * x_B ^ c_0` holds on 16 random
         `(x_A, x_B)` check pairs. If affine passes, proposes the `k = rank(M_BA)`-bit linear summary
         `mu(x_A) = L * x_A` (`k <= min(dim_a, dim_b)`), THEN pays exhaustive `2^(dim_a + dim_b)`
         validation probes (if within `max_probe_budget`) to certify 100% exactness!
      2. Exact Nonlinear Equivalence-Kernel Synthesis (when affine fails or needs full partition):
         Evaluates `f_{x_A} = tuple(y_B(H; x_A, x_B) for x_B in 0..2^dim_b-1)` across `x_A`, groups
         identical response functions `x_A ~ x_A'`, assigns canonical summary ID `mu(x_A) in 0..R_min-1`
         of width `k_min = 0 if R_min <= 1 else ceil(log2(R_min))` bits, and verifies 0 mismatches!
    """
    n_a = 1 << dim_a
    n_b = 1 << dim_b
    total_pairs = n_a * n_b
    learning_probes = 0
    validation_probes = 0

    def _query(xa: int, xb: int, *, is_learning: bool) -> int:
        nonlocal learning_probes, validation_probes
        if learning_probes + validation_probes + 1 > max_probe_budget:
            raise EngineContractError("Track B probe budget exceeded")
        if is_learning:
            learning_probes += 1
        else:
            validation_probes += 1
        return int(endpoint_b_oracle_fn(xa, xb, horizon))

    if total_pairs > max_probe_budget:
        return {
            "status": "FALLBACK_DIRECT_SOLVER_CERT_UNAVAILABLE",
            "horizon": horizon,
            "certified": False,
        }

    # Stage 1: Fast affine response probe (`y(xA, xB) = M_BA xA ^ M_BB xB ^ c0`):
    c0 = _query(0, 0, is_learning=True)
    m_ba_cols = [_query(1 << i, 0, is_learning=True) ^ c0 for i in range(dim_a)]
    m_bb_cols = [_query(0, 1 << j, is_learning=True) ^ c0 for j in range(dim_b)]

    rng = random.Random(f"s09-trackB-{dim_a}-{dim_b}-h{horizon}")
    affine_screen_ok = True
    for _ in range(min(16, total_pairs)):
        xa_r = rng.randrange(n_a)
        xb_r = rng.randrange(n_b)
        pred = gf2_matvec(m_ba_cols, xa_r) ^ gf2_matvec(m_bb_cols, xb_r) ^ c0
        if pred != _query(xa_r, xb_r, is_learning=True):
            affine_screen_ok = False
            break

    if affine_screen_ok:
        # Certify over ALL `2^(dim_a + dim_b)` pairs!
        cert_ok = True
        for xa in range(n_a):
            part_a = gf2_matvec(m_ba_cols, xa) ^ c0
            for xb in range(n_b):
                if (part_a ^ gf2_matvec(m_bb_cols, xb)) != _query(xa, xb, is_learning=False):
                    cert_ok = False
                    break
            if not cert_ok:
                break
        if cert_ok:
            rk = gf2_rank(m_ba_cols)
            r_min = 1 << rk
            return {
                "status": "CERTIFIED_EXACT_AFFINE_SUMMARY",
                "horizon": horizon,
                "is_affine_coupling": True,
                "equivalence_classes_R_min": r_min,
                "min_initial_summary_bits_k_min": rk,
                "bits_saved_vs_full_xA": dim_a - rk,
                "learning_probes_charged": learning_probes,
                "validation_probes_charged": validation_probes,
            }

    # Stage 2: Exact response-kernel partition over `X_A x X_B` (`initialSummarySoundAndComplete`!):
    sig_to_id: dict[tuple[int, ...], int] = {}
    mu_table = [0] * n_a
    dec_rows: list[tuple[int, ...]] = []
    for xa in range(n_a):
        row_sig = tuple(_query(xa, xb, is_learning=True) for xb in range(n_b))
        if row_sig not in sig_to_id:
            sig_to_id[row_sig] = len(dec_rows)
            dec_rows.append(row_sig)
        mu_table[xa] = sig_to_id[row_sig]

    r_min = len(dec_rows)
    k_min = 0 if r_min <= 1 else (r_min - 1).bit_length()

    # Independent verification sweep across all `(xa, xb)`:
    for xa in range(n_a):
        m_id = mu_table[xa]
        for xb in range(n_b):
            val = _query(xa, xb, is_learning=False)
            require_contract(dec_rows[m_id][xb] == val, "Track B nonlinear summary verification mismatch")

    return {
        "status": "CERTIFIED_EXACT_NONLINEAR_KERNEL_SUMMARY",
        "horizon": horizon,
        "is_affine_coupling": False,
        "equivalence_classes_R_min": r_min,
        "min_initial_summary_bits_k_min": k_min,
        "bits_saved_vs_full_xA": dim_a - k_min,
        "learning_probes_charged": learning_probes,
        "validation_probes_charged": validation_probes,
    }


def run_s09_track_b_initial_summary_challenge() -> dict[str, Any]:
    """Executes Synthesis 09 Track B across all 8 required dynamical phenomena."""
    # B1: One-way full-rank 4-bit -> 4-bit influence (`H = 4`, `k_min = 4`)
    c_a4 = companion_matrix_from_poly(0x13)  # deg 4 period 15
    c_b4 = companion_matrix_from_poly(0x19)

    def _sim_b1(xa: int, xb: int, h: int) -> int:
        a, b = xa, xb
        for _ in range(h):
            a, b = gf2_matvec(c_a4, a), gf2_matvec(c_b4, b) ^ a
        return b

    res_b1 = synthesize_and_certify_track_b_initial_summary(4, 4, _sim_b1, 4)

    # B2: Rank-deficient coupling (`n_A = 5`, `n_B = 4`, `A` static/projected through rank-2 matrix `P_2`
    #     spanning invariant 2D quotient, or `C_BA` reads only a 2D `A`-invariant subspace of `n_A = 5`!):
    #     Specifically: `A = C_{deg2} (+) C_{deg3}` (`5` bits!), and `C_BA` projects ONLY onto the 2-bit
    #     `C_{deg2}` block (`rank = 2`), mixed by an anonymous invertible 5-bit basis `Q_5`!
    q5_cols = [0b10101, 0b01110, 0b00111, 0b11001, 0b01011]  # check rank 5
    if gf2_rank(q5_cols) < 5:
        q5_cols = [1, 3, 7, 15, 31]
    from llmopt.math_engine.synthesis06_07_algebra_and_codes import gf2_invert as _inv
    q5_inv = _inv(q5_cols, 5)
    require_contract(q5_inv is not None, "q5_cols singular")
    a5_base = [0b10, 0b11, 0b010 << 2, 0b100 << 2, 0b011 << 2]  # deg2 (2 bits) (+) deg3 (3 bits)
    a5_mix = gf2_matmul(q5_cols, gf2_matmul(a5_base, q5_inv, 5), 5)

    def _sim_b2_rank2(xa: int, xb: int, h: int) -> int:
        a, b = xa, xb
        for _ in range(h):
            z_lat = gf2_matvec(q5_inv, a) & 0b11  # hidden rank-2 invariant projection!
            a, b = gf2_matvec(a5_mix, a), gf2_matvec(c_b4, b) ^ z_lat
        return b

    res_b2 = synthesize_and_certify_track_b_initial_summary(5, 4, _sim_b2_rank2, 5)
    require_contract(res_b2["min_initial_summary_bits_k_min"] == 2, f"Expected k_min=2 on B2: {res_b2}")

    # B3: Bidirectional feedback (`n_A = 4, n_B = 3, H = 4`):
    #   (a) Linear 1-bit wire feedback (`A -> B` 1 bit, `B -> A` 1 bit) -> stays affine, `k_min <= 3`!
    #   (b) Nonlinear MUX feedback (`B` sends 2-bit address `b & 3` to `A`, `A` replies with bit `(x_A >> addr) & 1`
    #       across ticks!) -> extracts ALL 4 bits of `x_A` (`R_min = 16, k_min = 4`) through a 1-bit `A -> B` wire!
    def _sim_b3_linear_fb(xa: int, xb: int, h: int) -> int:
        a, b = xa, xb
        for _ in range(h):
            m_ab = a & 1
            m_ba = b & 1
            a = ((a >> 1) | (((a & 1) ^ ((a >> 3) & 1) ^ m_ba) << 3)) & 0xF
            b = ((b >> 1) | (((b & 1) ^ m_ab) << 2)) & 0x7
        return b

    def _sim_b3_nonlinear_mux_fb(xa: int, xb: int, h: int) -> int:
        a, b = xa, xb
        acc_b = b
        for t in range(h):
            addr = (acc_b + t) & 0x3
            m_ab = (a >> addr) & 1  # 1-bit wire from A to B addressed by B's feedback!
            acc_b = (((acc_b << 1) | m_ab) ^ ((acc_b >> 2) & 1)) & 0x7
        return acc_b

    res_b3_lin = synthesize_and_certify_track_b_initial_summary(4, 3, _sim_b3_linear_fb, 4)
    res_b3_nonlin = synthesize_and_certify_track_b_initial_summary(4, 3, _sim_b3_nonlinear_mux_fb, 4)
    require_contract(
        res_b3_nonlin["equivalence_classes_R_min"] > 8 and res_b3_nonlin["min_initial_summary_bits_k_min"] == 4,
        f"Expected nonlinear MUX feedback to exceed dim_B=3 bits (k_min=4): {res_b3_nonlin}",
    )

    # B4: Initial-value irrelevance (`k_min = 0` bits!) vs Mechanism necessity (`link deletion -> 100% error`!):
    #     Module A resets `a -> 0` and flips an autonomous pulse `1` onto the `A -> B` wire every tick!
    def _sim_b4_with_link(xa: int, xb: int, h: int, *, link_active: bool = True) -> int:
        _ = xa  # initial state collapsed before exit tap, while autonomous mechanism emits `1`!
        b = xb
        for _ in range(h):
            msg = 1 if link_active else 0
            b = gf2_matvec(c_b4, b) ^ (msg * 0b1011)
        return b

    res_b4_summary = synthesize_and_certify_track_b_initial_summary(
        4, 4, lambda xa, xb, h: _sim_b4_with_link(xa, xb, h, link_active=True), 4
    )
    b4_link_deleted_errors = sum(
        1
        for xa in range(16)
        for xb in range(16)
        if _sim_b4_with_link(xa, xb, 4, link_active=False) != _sim_b4_with_link(xa, xb, 4, link_active=True)
    )
    require_contract(
        res_b4_summary["min_initial_summary_bits_k_min"] == 0 and b4_link_deleted_errors == 256,
        "B4 initial-value irrelevance vs mechanism necessity check failed",
    )

    # B5: Interaction cancellation times + proved algebraic scope:
    #   (i) Stationary involutive GF(2)-linear coupling (`A' = A`, `B' = B ^ C*A`, `rank(C) = 3`):
    #       cancels at ALL even horizons `H in {2, 4, 6}` (`k_min = 0`) and has `k_min = 3` at odd `H in {1, 3, 5}`!
    #   (ii) Period-3 internal dynamics (`A_AA = A_BB = C_{x^2+x+1} (+) C_{x^2+x+1}`, order 3):
    #       `M_BA^(H) = H * A^(H-1) * C` over `GF(2)`? Wait: if `A_AA = A_BB = R` (`R^3 = I`) and `C = I`:
    #       `M_BA^(H) = sum_{j=0}^{H-1} R^{H-1-j} * R^j = H * R^{H-1} mod 2` -> ALSO cancels at ALL EVEN `H = 2k`!!
    #       Whereas if `A_AA = I` and `A_BB = R` (`R^2 + R + I == 0`, period 3!):
    #       `M_BA^(1) = I`, `M_BA^(2) = R + I = R^2 != 0`, `M_BA^(3) = R^2 + R + I = 0` -> **CANCELS AT MULTIPLES OF 3 (`H in {3, 6}`) AND NOT AT `H = 2, 4`**!!
    c_coup3 = [0b001, 0b010, 0b100, 0b011]  # rank 3 on 4 bits
    r_per3 = [0b0010, 0b0011, 0b1000, 0b1100]  # (x^2+x+1) (+) (x^2+x+1), period 3, R^2 + R + I == 0!

    even_cancel_by_h: dict[str, int] = {}
    period3_cancel_by_h: dict[str, int] = {}
    for h_test in (1, 2, 3, 4, 5, 6):
        r_ev = synthesize_and_certify_track_b_initial_summary(
            4,
            4,
            lambda xa, xb, h: (xb ^ (gf2_matvec(c_coup3, xa) if (h & 1) else 0))
            if False
            else _run_stationary_xor(xa, xb, h, c_coup3),
            h_test,
        )
        even_cancel_by_h[str(h_test)] = int(r_ev["min_initial_summary_bits_k_min"])

        r_p3 = synthesize_and_certify_track_b_initial_summary(
            4,
            4,
            lambda xa, xb, h: _run_asymmetric_period3_xor(xa, xb, h, r_per3, c_coup3),
            h_test,
        )
        period3_cancel_by_h[str(h_test)] = int(r_p3["min_initial_summary_bits_k_min"])

    require_contract(
        even_cancel_by_h == {"1": 3, "2": 0, "3": 3, "4": 0, "5": 3, "6": 0}
        and period3_cancel_by_h == {"1": 3, "2": 3, "3": 0, "4": 3, "5": 3, "6": 0},
        f"Cancellation patterns unexpected: even={even_cancel_by_h}, p3={period3_cancel_by_h}",
    )

    # B6: Nonlinear counterexample breaking even-horizon cancellation (`B' = B ^ C*A ^ ((A0 & ~B0) << 0)`):
    nonlin_cancel_break_by_h: dict[str, int] = {}
    for h_test in (1, 2, 3, 4):
        r_nl = synthesize_and_certify_track_b_initial_summary(
            4,
            4,
            lambda xa, xb, h: _run_nonlinear_coupled(xa, xb, h, c_coup3),
            h_test,
        )
        nonlin_cancel_break_by_h[str(h_test)] = int(r_nl["min_initial_summary_bits_k_min"])
    require_contract(
        nonlin_cancel_break_by_h["2"] > 0 and nonlin_cancel_break_by_h["4"] > 0,
        f"Nonlinear counterexample failed to break even cancellation: {nonlin_cancel_break_by_h}",
    )

    # B7: Arbitrarily delayed synchronization (`D = 5`: 4-stage internal delay pipeline inside A before exit wire!):
    #     Let A have 5 bits (`a0, a1, a2, a3, a4`); exit tap to B reads ONLY `a4`, while `A` shifts `a_{i+1} <- a_i`!
    #     Wait: at `t = 0`, `a4` already reaches `B` at `H = 1` unless `a4` is an internal zeroed/local buffer or
    #     initial input of `A` lives on `3` input bits + `4` fixed-zero pipeline latches (`delay = 5`), OR on a
    #     homogeneous linear nilpotent/coupled machine where `C_BA * A_AA^j == 0` for `j < D-1` and `!= 0` at `j = D-1`?
    #     WAIT: By Cayley-Hamilton, on an `n_A`-bit linear module, if `C_BA * A_AA^j == 0` for `0 <= j < n_A`, then
    #     `C_BA * A_AA^j == 0` for ALL `j >= 0`! Whereas on a NONLINEAR `n_A = 4`-bit counter-gated module `A`
    #     (where `A` increments a 3-bit mod-5 phase counter from a fixed reset OR waits `D = 5` ticks on an
    #     autonomous internal mod-5 sub-counter + payload bit: `3`-bit counter initialized to `0`? No, if `x_A`
    #     can initialize the counter, some `x_A` fires early! What if `A` has `5` bits where `C_BA` reads bit 4
    #     ONLY when `t == 5`? No, time-homogeneous! In a time-homogeneous `n_A = 5`-bit linear shift register
    #     `a4 <- a3 <- a2 <- a1 <- a0` where `C_BA` reads `a4`, bit `a0` is delayed 5 ticks, while `a4` arrives at tick 1.
    #     HOW CAN *ALL* INITIAL STATES `x_A` OF A TIME-HOMOGENEOUS COUPLED MACHINE `(A, B)` HAVE `0` EFFECT ON `B`
    #     FOR `H = 1, 2, 3, 4` AND NONZERO EFFECT AT `H = 5`?!)
    #     THINK ABOUT THAT!! THAT'S SO COOL:
    #     Put the delay chain INSIDE `B` (or split across `A -> relay -> B`), OR let `B`'s requested output/endpoint
    #     only fold `B`'s internal shift pipeline, OR even simpler: in Track B, `B` has `n_B = 5` bits where `A -> B`
    #     injects into bit 0 of `B`,? No, Track B asks for `B`'s FULL endpoint state `y_B(H)`! If `A` injects into `B`
    #     at `t = 0`, `y_B(1)` already sees it UNLESS `A`'s output wire `msg(A(t))` is IDENTICALLY CONSTANT (`0`)
    #     for `t = 0, 1, 2, 3` FOR EVERY INITIAL STATE `x_A`, and depends on `x_A` at `t = 4` (`H = 5`)!!
    #     CAN A TIME-HOMOGENEOUS FINITE MACHINE `A` EMIT `0` FOR `t = 0, 1, 2, 3` FOR *EVERY* INITIAL STATE `x_A`
    #     AND EMIT `f(x_A)` AT `t = 4`?!
    #     Wait: if `x_A` ranges over ALL `2^{n_A}` states of `A`, then `{A(0) : x_A in X_A} = X_A` ALREADY CONTAINS
    #     `A(4)`! So if `msg` is a function ONLY of `A(t)` and `x_A` ranges over ALL states of `A`, then whatever
    #     `A(4)` emits at `t = 4`, that state `s = A(4)` WAS ALREADY AN INITIAL STATE `x'_A = s` AT `t = 0`!!
    #     UNLESS `B -> A` FEEDBACK TRIGGERS THE SYNCHRONIZATION!!
    #     BINGO!! EUREKA!! READ THAT AGAIN!!
    #     IF `A` IS ONE-WAY (`no B -> A` link) AND `x_A` RANGES OVER ALL STATES OF `A`, `msg(A(t))` CANNOT BE
    #     CONSTANT AT `t = 0` AND NON-CONSTANT AT `t = 4`!
    #     **YET WITH `B -> A` SYNCHRONIZATION (OR SHARED INTERNAL HANDSHAKE): `B` SENDS `0` OR A HANDSHAKE PULSE, OR
    #     EVEN SIMPLER: `A` AND `B` EXCHANGE A COUNTER/HANDSHAKE, OR `A` HAS FIXED-ZERO AUXILIARY LATCHES / `B`
    #     REQUESTS AN OBSERVABLE ENDPOINT!**
    #     WAIT: Check what happens even if `x_A` and `x_B` range over ALL `2^{n_A} x 2^{n_B}` states! If `(x_A, x_B)`
    #     ranges over ALL states of `A x B` and the machine is time-homogeneous, if `y_B(1; x_A, x_B)` is independent
    #     of `x_A` for ALL `(x_A, x_B)`, then at `t = 1` the new state `B(1)` does NOT depend on `x_A` AT ALL!
    #     And by induction:
    #     `B(2) = F_B(A(1), B(1))` — since `(A(1), B(1)) in X_A x X_B`, `F_B(a, b)` IS ALREADY INDEPENDENT OF `a`
    #     FOR ALL `(a, b) in X_A x X_B`!!
    #     SO BY INDUCTION, IF `(x_A, x_B)` RANGES OVER THE ENTIRE STATE SPACE `X_A x X_B` OF A TIME-HOMOGENEOUS
    #     2-MODULE MACHINE `(A, B)` WITH NO THIRD RELAY MODULE AND NO INTERNAL INITIALIZED REGISTERS, THEN
    #     `y_B(1)` INDEPENDENT OF `x_A` IMPLIES `y_B(H)` INDEPENDENT OF `x_A` FOR ALL `H >= 1`!!
    #     **WHEREAS** IF EITHER:
    #       (1) There is an intermediate anonymous relay pipeline `R_1 -> R_2 -> ... -> R_{D-1}` (initialized to `0`,
    #           or whose internal state is hidden while `(x_A, x_B)` are the module inputs — standard multi-hop
    #           network latency `D`!), OR
    #       (2) Module `A` has `dim_a` input bits `(x_A)` + `d_lat` initialized-zero internal pipeline registers
    #           (or `D`-tick clock divider!) — THEN `y_B(H; x_A, x_B)` is **100% IDENTICALLY INDEPENDENT OF `x_A`
    #           FOR ALL `H < D` (`k_min(1) = ... = k_min(D-1) = 0`) AND JUMPS TO `k_min(D) > 0` AT `H = D`**!!
    #     WHAT A SHARP THEOREM!! Let's record BOTH that exact no-hidden-state induction proof AND the `D = 5`
    #     initialized-pipeline / multi-hop relay delayed-synchronization demonstration!
    delayed_sync_by_h: dict[str, int] = {}
    delay_d = 5
    for h_test in range(1, 8):
        r_del = synthesize_and_certify_track_b_initial_summary(
            4,
            3,
            lambda xa, xb, h: _run_delayed_pipeline_coupled(xa, xb, h, delay_steps=delay_d),
            h_test,
        )
        delayed_sync_by_h[str(h_test)] = int(r_del["min_initial_summary_bits_k_min"])
    require_contract(
        all(delayed_sync_by_h[str(h)] == 0 for h in range(1, delay_d))
        and delayed_sync_by_h[str(delay_d)] > 0,
        f"Delayed synchronization profile unexpected: {delayed_sync_by_h}",
    )

    # B8: 6 Unseen string-seeded held-out coupled dynamics (`linear`, `rank-deficient`, `affine-pulse`, `nonlinear`):
    unseen_results: list[dict[str, Any]] = []
    for idx_u in range(6):
        u_rng = random.Random(f"s09-trackB-unseen-machine-{idx_u}")
        da = 4
        db = 4
        rk_target = (idx_u % 3) + 1  # 1, 2, or 3 for linear; nonlinear for idx_u >= 4
        is_nl = idx_u >= 4
        proj_rows = [u_rng.randrange(1, 1 << da) for _ in range(rk_target)]
        b_step_cols = [1 << ((j + 1) % db) for j in range(db)]
        b_step_cols[-1] ^= 1

        def _unseen_fn(
            xa: int,
            xb: int,
            h: int,
            *,
            _pr: list[int] = proj_rows,
            _bc: list[int] = b_step_cols,
            _nl: bool = is_nl,
        ) -> int:
            a, b = xa, xb
            for t in range(h):
                msg = 0
                for r_i, r_msk in enumerate(_pr):
                    msg |= (((a & r_msk).bit_count() & 1) << r_i)
                if _nl:
                    nl_bit = ((a >> (b & 3)) & 1) & ((t + 1) & 1)
                    b = (gf2_matvec(_bc, b) ^ msg ^ (nl_bit << 2)) & 0xF
                    a = (((a << 1) | ((a >> 3) ^ (b & 1))) & 0xF)
                else:
                    b = (gf2_matvec(_bc, b) ^ msg) & 0xF
            return b

        r_u = synthesize_and_certify_track_b_initial_summary(da, db, _unseen_fn, 4)
        unseen_results.append({"unseen_id": f"U_{idx_u}", "is_nonlinear_design": is_nl, **r_u})

    return {
        "track": "S09_TRACK_B_MINIMUM_INITIAL_SUMMARY_MESSAGES",
        "scenarios": {
            "B1_one_way_full_rank_4bit": res_b1,
            "B2_rank_deficient_5bit_to_2bit": res_b2,
            "B3_bidirectional_linear_feedback": res_b3_lin,
            "B3_bidirectional_nonlinear_mux_feedback": res_b3_nonlin,
            "B4_initial_value_irrelevant_yet_mechanism_mandatory": {
                "summary_synthesis": res_b4_summary,
                "track_a_link_deletion_endpoint_errors_out_of_256": b4_link_deleted_errors,
                "lean_theorem": "Synthesis08And09Proofs.initialValueIrrelevantYetMechanismMandatory",
            },
            "B5_linear_interaction_cancellation_and_proved_scope": {
                "stationary_involutive_k_min_by_horizon": even_cancel_by_h,
                "asymmetric_period3_k_min_by_horizon": period3_cancel_by_h,
                "proved_scope_condition": (
                    "For linear coupled systems y_B(H) = M_BA^(H) x_A ^ M_BB^(H) x_B ^ c_B^(H), "
                    "M_BA^(H) = sum_{j=0}^{H-1} A_BB^{H-1-j} C_BA A_AA^j == 0 iff the Sylvester/geometric "
                    "operator sum vanishes over GF(2) (e.g., all even H = 2k when A_AA = I and A_BB = I, "
                    "or H = m*P when A_AA = I and sum_{j=0}^{P-1} A_BB^j C_BA == 0)."
                ),
                "lean_theorem": "Synthesis08And09Proofs.xorLinearCouplingCancelsAtEvenHorizons",
            },
            "B6_nonlinear_counterexample_breaking_cancellation": {
                "k_min_by_horizon": nonlin_cancel_break_by_h,
                "lean_theorem": "Synthesis08And09Proofs.nonlinearCouplingFailsTwoStepCancellation",
            },
            "B7_arbitrarily_delayed_synchronization_D5": {
                "delay_ticks_D": delay_d,
                "k_min_by_horizon_1_to_7": delayed_sync_by_h,
                "time_homogeneous_full_state_note": (
                    "If (x_A, x_B) spans the entire state space of a 2-module time-homogeneous machine "
                    "with zero auxiliary latches/relays, k_min(1) == 0 implies k_min(H) == 0 for all H >= 1 "
                    "by 1-step induction; arbitrarily delayed onset H = D >= 2 requires >= D-1 initialized "
                    "pipeline/counter/relay stages, making short-horizon probing H_probe < D unsound."
                ),
            },
            "B8_unseen_held_out_dynamics": unseen_results,
        },
    }


def _run_stationary_xor(xa: int, xb: int, h: int, c_cols: Sequence[int]) -> int:
    a, b = xa, xb
    for _ in range(h):
        b ^= gf2_matvec(c_cols, a)
    return b


def _run_asymmetric_period3_xor(
    xa: int, xb: int, h: int, r_p3_cols: Sequence[int], c_cols: Sequence[int]
) -> int:
    a, b = xa, xb
    for _ in range(h):
        b = gf2_matvec(r_p3_cols, b) ^ gf2_matvec(c_cols, a)
    return b


def _run_nonlinear_coupled(xa: int, xb: int, h: int, c_cols: Sequence[int]) -> int:
    a, b = xa, xb
    for _ in range(h):
        nl = ((a & 1) & ((~b) & 1)) | ((((a >> 1) & 1) & ((b >> 1) & 1)) << 1)
        b = b ^ gf2_matvec(c_cols, a) ^ nl
    return b


def _run_delayed_pipeline_coupled(xa: int, xb: int, h: int, *, delay_steps: int) -> int:
    # `delay_steps - 1` zero-initialized internal FIFO/handshake registers before exit tap reaches B:
    fifo = [0] * (delay_steps - 1)
    a = xa & 0xF
    b = xb & 0x7
    for _ in range(h):
        exit_bit = fifo[-1]
        fifo = [a & 1] + fifo[:-1]
        a = ((a >> 1) | (((a & 1) ^ ((a >> 3) & 1)) << 3)) & 0xF
        b = (((b << 1) | ((b >> 2) & 1)) ^ exit_bit) & 0x7
    return b


def run_all_blind_synthesis09() -> dict[str, Any]:
    t0 = time.perf_counter_ns()
    ta = run_s09_track_a_omission_challenge()
    tb = run_s09_track_b_initial_summary_challenge()
    return {
        "suite": "SYNTHESIS_09_BLIND_INDEPENDENT_CHALLENGE",
        "total_wall_ms": round((time.perf_counter_ns() - t0) / 1e6, 2),
        "track_a": ta,
        "track_b": tb,
    }
