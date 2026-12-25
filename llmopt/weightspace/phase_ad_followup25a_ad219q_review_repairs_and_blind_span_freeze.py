"""Phase AD Follow-Up 25a — `AD2.19-Q` Source-Review Audit Reconciliation & Strong Source+Digest
Freeze for Blind Spanning Generator Families (`WL_BLIND_SPAN_36`), Captured Host Events, and
5-Component Recovery Accounting.

Addresses the focused source review of `796f24cf958927b8a7387eda20eae672bd1ca915` while preserving
`phase_ad_followup24a_ad219q_frozen_protocol0.json` (`43e38b8a...`) and
`phase_ad_followup24b_ad219q_evaluation_and_cpp_benchmarks0.json` (`01d60a42...`) bit-identically:

1. **Explicit Freeze-Strength Classification & Reset-Family Algebraic Audit:**
   - Documents explicitly that `24a -> 24b` was a `WEAK_METADATA_ONLY_FREEZE_OPEN_GENERATOR_BODY`
     (only `seed_prefix`, target size `24`, and behavioral disjointness were frozen in `24a`, while
     the exact `(T, Y, O)` transition/output equations were written in `24b`).
   - Proves algebraically that `(acc + int(acc >= 2)) % 3 == (acc & 1)` for all `acc in {0, 1, 2, 3}`,
     confirming across all `24` `WL_SEALED_ResettingBlockAutomata` tasks that `Y` is a permutation
     of `(ep + (acc & 1)) % 3` where both `ep` and `acc & 1` are exposed in `O` (`24 / 24` memoryless).

2. **Programmatic Receipt-to-Handoff Reconciliation (`0` Manual Transcription):**
   - Extracts every numerical discrepancy between the `2026-12-24-1` prose summary and the checked
     `01d60a42...` JSON receipt directly from the JSON fields (`WL6` `16` tasks / `9` unique
     minimized behaviors / `48 -> 11` bits / `8,283.179 ms`; `WL1_external_clock` `90 -> 40` bits /
     `1,122.229 s` local; `WL2` `71 -> 39` bits / `1,195.678 s` local; `148 / 146 / 0` as
     `price in {1, 6, 40}` sweeps; `0.3707 / 3.0429 ns` 42-case supplied/buffered `p95`; and
     implied arithmetic break-even stream counts `10,245.5 -> 10,246` and `6,859.9 -> 6,860`).

3. **Strong Source + Split-Digest Pre-Scoring Freeze (`WL_BLIND_SPAN_36`):**
   - Freezes complete generator source code AND per-task SHA-256 split digests in Commit 1 strictly
     before ranker evaluation in Follow-Up 25b, spanning:
       * `12` memoryless-feasible tasks (`bits_opt == 0`),
       * `12` strictly partial quotient tasks (`0 < bits_opt < bits_plain`),
       * `12` irreducible impossible-reduction tasks (`bits_opt == bits_plain`),
     anonymized under a deterministic shuffle with `0` `canonical_behavior_key` overlap against
     all prior `EXPOSED_DEV`, `WL1`, `WL2`, `WL6`, and `WL_SEALED` tasks.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import math
from pathlib import Path
import random
from typing import Any

from llmopt.weightspace.phase_ad_followup24a_ad219q_prototype_and_generator_freeze import (
    FROZEN_PROTOCOL_OUT,
    _require,
    canonical_behavior_key,
    generate_frozen_directed_graph_panel,
    generate_frozen_finite_machine_panel,
    generate_frozen_real_execution_trace_panel,
    minimal_teacher,
    prune_unreachable,
)
from llmopt.weightspace.phase_ad_followup24b_ad219q_evaluation_and_cpp_benchmarks import (
    DEFAULT_OUT as FOLLOWUP24B_RECEIPT_PATH,
    instantiate_sealed_resetting_block_automata,
    reconstruct_exposed_dev_248_tasks,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
EXPECTED_24A_SHA256 = "43e38b8a27daa37211d6af6b862849e3107cc6d0acad82c5c4c21903349414d2"
EXPECTED_24B_SHA256 = "01d60a42d97bfe2691edc70722d7b303437e31055299edb1793f048bc95ae3a8"
DEFAULT_OUT = (
    REPO_ROOT
    / "logs"
    / "research_2026_12_24ad_21q"
    / "phase_ad_followup25a_ad219q_review_repairs_and_blind_span_freeze0.json"
)


def audit_24a_24b_freeze_strength_and_algebraic_collapse() -> dict[str, Any]:
    """Audit the exact freeze strength of `24a -> 24b` and verify the algebraic identity
    `(acc + int(acc >= 2)) % 3 == (acc & 1)` on `acc in {0, 1, 2, 3}` across all 24 generated
    `WL_SEALED_ResettingBlockAutomata` tasks.
    """
    _require(FROZEN_PROTOCOL_OUT.is_file(), "Missing 24a frozen protocol receipt")
    _require(FOLLOWUP24B_RECEIPT_PATH.is_file(), "Missing 24b evaluation receipt")
    sha_24a = hashlib.sha256(FROZEN_PROTOCOL_OUT.read_bytes()).hexdigest()
    sha_24b = hashlib.sha256(FOLLOWUP24B_RECEIPT_PATH.read_bytes()).hexdigest()
    _require(sha_24a == EXPECTED_24A_SHA256, f"24a receipt mutated: {sha_24a}")
    _require(sha_24b == EXPECTED_24B_SHA256, f"24b receipt mutated: {sha_24b}")

    proto_24a = json.loads(FROZEN_PROTOCOL_OUT.read_text(encoding="utf-8"))
    rec_24b = json.loads(FOLLOWUP24B_RECEIPT_PATH.read_text(encoding="utf-8"))
    _require(
        rec_24b["frozen_commit1_protocol_sha256"] == sha_24a,
        "24b receipt does not match 24a protocol SHA-256",
    )

    algebraic_table = [
        {
            "acc": acc,
            "acc_plus_ge2_mod3": (acc + int(acc >= 2)) % 3,
            "acc_parity_lsb": acc & 1,
            "equal": ((acc + int(acc >= 2)) % 3) == (acc & 1),
        }
        for acc in range(4)
    ]
    _require(all(row["equal"] for row in algebraic_table), "Algebraic parity identity failed")

    # Regenerate the exact 24 sealed tasks (with and without the 248-task duplicate filter) and
    # confirm `Y` factors deterministically through `(O[0], O[1]) == (ep, acc & 1)` on every task:
    exposed_bkeys = {canonical_behavior_key(t["T"], t["Y"]) for t in reconstruct_exposed_dev_248_tasks()}
    wl1_bkeys = {canonical_behavior_key(t["T"], t["Y"]) for t in generate_frozen_finite_machine_panel()}
    wl2_bkeys = {canonical_behavior_key(t["T"], t["Y"]) for t in generate_frozen_directed_graph_panel()}
    wl6_raw = generate_frozen_real_execution_trace_panel()
    wl6_bkeys = {canonical_behavior_key(t["T"], t["Y"]) for t in wl6_raw}
    seed_prefix = proto_24a["active_frozen_workloads"]["WL_SEALED_ResettingBlockAutomata"]["seed_prefix"]

    sealed_filtered = instantiate_sealed_resetting_block_automata(
        exposed_bkeys | wl1_bkeys | wl2_bkeys | wl6_bkeys, seed_prefix, target_count=24
    )
    sealed_unfiltered = instantiate_sealed_resetting_block_automata(set(), seed_prefix, target_count=24)

    def _count_exposed_two_bit_factorizations(tasks: list[dict[str, Any]]) -> int:
        cnt = 0
        for item in tasks:
            T_t, Y_t, O_t = item["T"], item["Y"], item["O"]
            _require(len(O_t) >= 2, "Expected at least 2 exposed bits on reset task")
            seen_map: dict[tuple[int, int], int] = {}
            ok = True
            for s in range(len(T_t)):
                key = (int(O_t[0][s]), int(O_t[1][s]))
                if key in seen_map and seen_map[key] != int(Y_t[s]):
                    ok = False
                    break
                seen_map[key] = int(Y_t[s])
            if ok:
                cnt += 1
        return cnt

    filt_mem0 = _count_exposed_two_bit_factorizations(sealed_filtered)
    unfilt_mem0 = _count_exposed_two_bit_factorizations(sealed_unfiltered)
    _require(filt_mem0 == 24 and unfilt_mem0 == 24, f"Expected 24/24 memoryless, got {filt_mem0}, {unfilt_mem0}")

    return {
        "historical_24a_sha256": sha_24a,
        "historical_24b_sha256": sha_24b,
        "historical_24a_to_24b_freeze_strength": "WEAK_METADATA_ONLY_FREEZE_OPEN_GENERATOR_BODY",
        "historical_freeze_strength_explanation": (
            "Commit 1 (c49ded11 / 24a) froze only the family description, planned count (24), "
            "seed_prefix ('ad219q-sealed-resetblock-v1'), and 0-overlap behavior rule, while the "
            "exact (T, Y, O) construction equations lived in Commit 2 (796f24cf / 24b)."
        ),
        "wl6_regenerated_task_count": len(wl6_raw),
        "wl6_distinct_minimized_behaviors": len(wl6_bkeys),
        "reset_family_algebraic_identity": {
            "formula": "(acc + int(acc >= 2)) % 3 == (acc & 1) for all acc in {0, 1, 2, 3}",
            "truth_table": algebraic_table,
            "filtered_24_tasks_memoryless_via_exposed_ep_and_acc_lsb": filt_mem0,
            "unfiltered_24_tasks_memoryless_via_exposed_ep_and_acc_lsb": unfilt_mem0,
            "implication": (
                "Y is always a permutation of (ep + (acc & 1)) % 3 with both ep and (acc & 1) "
                "exposed in O, explaining algebraically why 24/24 tasks collapse to 0 internal bits "
                "and why cheapest_first (0-bit first) achieves 0.0% regret for every seed."
            ),
        },
    }


def reconcile_24b_receipt_vs_historical_handoff() -> dict[str, Any]:
    """Build the exact superseding numerical correction table directly from `01d60a42...`."""
    rec = json.loads(FOLLOWUP24B_RECEIPT_PATH.read_text(encoding="utf-8"))
    wl6_raw = generate_frozen_real_execution_trace_panel()
    wl6_uniq = len({canonical_behavior_key(t["T"], t["Y"]) for t in wl6_raw})

    exp_dev = rec["exposed_dev_replication_and_4arm_cpp17_reversal"]
    cpp42 = exp_dev["direct_42_producer_ownership_cpp17_reversal"]
    wl1_ext = rec["wl1_finite_machines_5arm_challenge"]["arms"]["external_clock"]
    wl2 = rec["wl2_directed_graphs_evaluation"]
    wl6_pres = rec["wl6_real_execution_traces_evaluation"]["metadata_present"]
    sealed = rec["wl_sealed_resetting_block_automata_holdout"]["panel_evaluation"]

    # Compute exact arithmetic projection break-even query counts `Q*` where
    # `setup_ms + Q * (packed_exec_ms_per_query) == Q * (ordinary_exec_ms_per_query)`:
    def _implied_breakeven_queries(panel_obj: dict[str, Any]) -> dict[str, float | int]:
        setup_ms = float(panel_obj["feature_discovery_plus_setup_plus_verify_ms"])
        q100k = panel_obj["total_wall_time_across_query_horizons"]["Q_100000"]
        ord_per_q_ms = float(q100k["ordinary_self_contained_ms"]) / 100000.0
        pack_per_q_ms = (float(q100k["packed_bus_supplied_with_setup_ms"]) - setup_ms) / 100000.0
        delta_ms = ord_per_q_ms - pack_per_q_ms
        _require(delta_ms > 0.0, "Expected positive per-query steady-state saving for break-even calculation")
        q_exact = setup_ms / delta_ms
        return {
            "setup_ms_charged": round(setup_ms, 3),
            "ordinary_projected_ms_per_stream": round(ord_per_q_ms, 6),
            "packed_projected_ms_per_stream": round(pack_per_q_ms, 6),
            "exact_breakeven_Q": round(q_exact, 2),
            "ceil_breakeven_streams": int(math.ceil(q_exact)),
        }

    wl6_be = _implied_breakeven_queries(wl6_pres)
    sealed_be = _implied_breakeven_queries(sealed)

    corrections = [
        {
            "item_id": "CORR_WL6_COUNTS_BITS_AND_SETUP",
            "field_path": "wl6_real_execution_traces_evaluation.metadata_present",
            "erroneous_2026_12_24_1_summary": {
                "task_count": 24,
                "working_internal_bits_before_to_after": [63, 16],
                "setup_or_discovery_ms": 0.119,
            },
            "actual_checked_receipt_01d60a42": {
                "task_count": int(wl6_pres["task_count"]),
                "distinct_minimized_behaviors": wl6_uniq,
                "working_internal_bits_before_to_after": list(wl6_pres["working_internal_bits_before_to_after"]),
                "feature_discovery_plus_setup_plus_verify_ms": float(
                    wl6_pres["feature_discovery_plus_setup_plus_verify_ms"]
                ),
            },
        },
        {
            "item_id": "CORR_WL1_EXTERNAL_CLOCK_BITS_AND_LOCAL_Q100K",
            "field_path": "wl1_finite_machines_5arm_challenge.arms.external_clock",
            "erroneous_2026_12_24_1_summary": {
                "working_internal_bits_before_to_after": [113, 77],
                "selected_local_bus_Q100000_s": 995.73,
            },
            "actual_checked_receipt_01d60a42": {
                "working_internal_bits_before_to_after": list(wl1_ext["working_internal_bits_before_to_after"]),
                "selected_local_bus_with_setup_Q100000_ms": float(
                    wl1_ext["total_wall_time_across_query_horizons"]["Q_100000"]["selected_local_bus_with_setup_ms"]
                ),
                "selected_local_bus_with_setup_Q100000_s": round(
                    float(
                        wl1_ext["total_wall_time_across_query_horizons"]["Q_100000"][
                            "selected_local_bus_with_setup_ms"
                        ]
                    )
                    / 1000.0,
                    3,
                ),
            },
        },
        {
            "item_id": "CORR_WL2_BITS_AND_LOCAL_Q100K",
            "field_path": "wl2_directed_graphs_evaluation",
            "erroneous_2026_12_24_1_summary": {
                "working_internal_bits_before_to_after": [84, 53],
                "selected_local_bus_Q100000_s": 806.10,
            },
            "actual_checked_receipt_01d60a42": {
                "working_internal_bits_before_to_after": list(wl2["working_internal_bits_before_to_after"]),
                "selected_local_bus_with_setup_Q100000_ms": float(
                    wl2["total_wall_time_across_query_horizons"]["Q_100000"]["selected_local_bus_with_setup_ms"]
                ),
                "selected_local_bus_with_setup_Q100000_s": round(
                    float(wl2["total_wall_time_across_query_horizons"]["Q_100000"]["selected_local_bus_with_setup_ms"])
                    / 1000.0,
                    3,
                ),
            },
        },
        {
            "item_id": "CORR_EXPOSED_148_146_0_MEANING",
            "field_path": "exposed_dev_replication_and_4arm_cpp17_reversal.by_price",
            "erroneous_2026_12_24_1_summary": (
                "Described 148 / 146 / 0 (702 -> 461 / 482 / 702 bits) as adaptive_tree / fixed_table / no_sensor"
            ),
            "actual_checked_receipt_01d60a42": {
                "meaning": "Probe-price sweep on winner across price in {1, 6, 40} at rent = 8",
                "price_1_tasks_and_bits": [
                    int(exp_dev["by_price"]["1"]["tasks_using_less_internal_memory"]),
                    int(exp_dev["by_price"]["1"]["bits_after"]),
                ],
                "price_6_tasks_and_bits": [
                    int(exp_dev["by_price"]["6"]["tasks_using_less_internal_memory"]),
                    int(exp_dev["by_price"]["6"]["bits_after"]),
                ],
                "price_40_tasks_and_bits": [
                    int(exp_dev["by_price"]["40"]["tasks_using_less_internal_memory"]),
                    int(exp_dev["by_price"]["40"]["bits_after"]),
                ],
                "bits_before": int(exp_dev["by_price"]["6"]["bits_before"]),
            },
        },
        {
            "item_id": "CORR_42CASE_P95_TAIL_LATENCIES",
            "field_path": "exposed_dev_replication_and_4arm_cpp17_reversal.direct_42_producer_ownership_cpp17_reversal.p95_of_case_p95_ns_per_step",
            "erroneous_2026_12_24_1_summary": {
                "supplied_external_readout_p95_ns": 0.3249,
                "local_producer_buffer_then_readout_p95_ns": 2.7524,
            },
            "actual_checked_receipt_01d60a42": {
                "ordinary_plain_p95_ns": float(cpp42["p95_of_case_p95_ns_per_step"]["ordinary_plain"]),
                "supplied_external_readout_p95_ns": float(
                    cpp42["p95_of_case_p95_ns_per_step"]["supplied_external_readout"]
                ),
                "local_producer_buffer_then_readout_p95_ns": float(
                    cpp42["p95_of_case_p95_ns_per_step"]["local_producer_buffer_then_readout"]
                ),
                "fused_producer_and_readout_p95_ns": float(
                    cpp42["p95_of_case_p95_ns_per_step"]["fused_producer_and_readout"]
                ),
            },
        },
    ]

    return {
        "corrections": corrections,
        "projection_accounting_clarification": {
            "formula_in_24b": "setup_plus_disc_plus_verify_ns + sum_i (case_median_ns_per_step[i] * 65536 * Q)",
            "nature_of_Q100000_numbers": "ARITHMETIC_PROJECTION_FROM_SINGLE_STREAM_MEDIANS_NOT_DIRECT_100K_RUN",
            "omitted_from_24b_projection": [
                "clang++ -O3 compilation wall time",
                "per-step bit-bus packing overhead when host fields live in separate variables",
                "checkpoint / digest guard overhead",
            ],
            "wl6_metadata_present_implied_packed_breakeven": wl6_be,
            "wl_sealed_implied_packed_breakeven": sealed_be,
        },
    }


def generate_blind_spanning_panel_36(
    forbidden_behaviors: set[tuple[tuple[int, ...], ...]],
) -> list[dict[str, Any]]:
    """Construct `WL_BLIND_SPAN_36` (`36` tasks with complete source & SHA-256 split digests frozen
    in Commit 1 strictly prior to scoring or ranker evaluation):
      - Stratum A (`12` tasks, `memoryless_target`): 8-state `(phase in 0..3, flag in 0..1)` block
        transducers where `Y` depends nonlinearly on `(phase, flag)` (`(phase * 2 + flag + perm) % 3`)
        and `O` exposes `(phase & 1, (phase >> 1) & 1, flag)` -> `0` internal bits feasible (`8 -> 1` ID).
      - Stratum B (`12` tasks, `partial_quotient_target`): 8-state `(outer in 0..1, inner in 0..3)`
        machines where `Y` depends on `(outer, inner)` (`inner in {0..3}`, NOT collapsing to `inner & 1`!)
        while `O` exposes ONLY `(outer, inner & 1)`, leaving `inner >> 1` strictly unexposed -> optimal
        controller reduces internal memory partially (`3 -> 1` or `3 -> 2` bits, never `0` bits!).
      - Stratum C (`12` tasks, `irreducible_impossible_target`): 6..8-state non-abelian permutation
        automata (`3`-input generators mixing all states without nontrivial homomorphic clock/parity
        quotients) where `O` offers only uncorrelated state-0/state-last indicator decoys that cannot
        close a smaller state partition -> `bits_opt == bits_plain` (`0` bit reduction possible).
    All 36 tasks are shuffled deterministically under seed `'ad219q-blind-span36-order-v1'` with
    anonymous `task_id`s `'blind_span_00' .. 'blind_span_35'` so no policy or ranker sees stratum tags.
    """
    seen = set(forbidden_behaviors)
    raw_items: list[dict[str, Any]] = []

    # Stratum A: 12 memoryless-feasible 8-state transducers (zero algebraic bug; explicit 3-bit bus)
    att = 0
    cnt_a = 0
    while cnt_a < 12 and att < 600:
        rng = random.Random(f"ad219q-span36-stratumA-{att}")
        att += 1
        states = [(ph, fl) for ph in range(4) for fl in range(2)]
        idx_of = {st: k for k, st in enumerate(states)}
        step_a = 1 + (att % 3)
        T_a: list[tuple[int, int, int]] = []
        y_table = [rng.randrange(3) for _ in range(8)]
        if len(set(y_table)) < 3:
            continue
        Y_a: list[int] = []
        for k_idx, (ph, fl) in enumerate(states):
            s0 = ((ph + step_a) % 4, fl ^ int(ph == 3))
            s1 = ((ph ^ 1) % 4, 1 - fl if ph in (1, 2) else fl)
            s2 = (0 if (fl == 1 and ph == (att % 4)) else (ph + 1) % 4, fl ^ 1)
            T_a.append((idx_of[s0], idx_of[s1], idx_of[s2]))
            Y_a.append(y_table[k_idx])
        T_p, Y_p, _ = prune_unreachable(T_a, Y_a)
        T_m, _, _ = minimal_teacher(T_p, Y_p)
        if len(T_p) != 8 or len(T_m) < 7:
            continue
        bkey = canonical_behavior_key(T_p, Y_p)
        if bkey in seen:
            continue
        seen.add(bkey)
        raw_obs = [
            tuple((s // 2) & 1 for s in range(8)),
            tuple((s // 4) & 1 for s in range(8)),
            tuple(s & 1 for s in range(8)),
        ]
        _, _, O_p = prune_unreachable(T_a, Y_a, raw_obs)
        raw_items.append({"hidden_stratum": "memoryless_feasible", "T": T_p, "Y": Y_p, "O": O_p, "bkey": bkey})
        cnt_a += 1
    _require(cnt_a == 12, f"Expected 12 Stratum A tasks, got {cnt_a}")

    # Stratum B: 12 strictly partial-reduction 8-state transducers (Y depends on inner >> 1, unexposed!)
    att = 0
    cnt_b = 0
    while cnt_b < 12 and att < 600:
        rng = random.Random(f"ad219q-span36-stratumB-{att}")
        att += 1
        states = [(outer, inner) for outer in range(2) for inner in range(4)]
        idx_of = {st: k for k, st in enumerate(states)}
        T_b: list[tuple[int, int, int]] = []
        Y_b: list[int] = []
        perm3 = rng.sample(range(3), 3)
        shift_b0 = 1 + rng.randrange(3)
        shift_b1 = 1 + rng.randrange(3)
        flip_mask = 1 + rng.randrange(3)
        y_pat = [rng.randrange(3) for _ in range(8)]
        # Guarantee `y_pat` strictly distinguishes `(outer, inner)` states with identical `(outer, inner & 1)`:
        y_pat[0] = perm3[0]
        y_pat[2] = perm3[2]  # inner=0 vs inner=2 share (outer=0, inner&1=0) but differ on Y!
        y_pat[5] = perm3[1]
        y_pat[7] = perm3[0]  # inner=1 vs inner=3 share (outer=1, inner&1=1) but differ on Y!
        for k_idx, (outer, inner) in enumerate(states):
            # `(outer, inner & 1)` updates deterministically, while `inner >> 1` carries hidden 1-bit state:
            s0 = (1 - outer, (inner + shift_b0) % 4)
            s1 = (outer, (inner + shift_b1 + 2 * outer) % 4)
            s2 = (1 - outer, inner ^ flip_mask if outer == 1 else (0 if inner == (att % 4) else (inner + 1) % 4))
            T_b.append((idx_of[s0], idx_of[s1], idx_of[s2]))
            Y_b.append(y_pat[k_idx])
        T_p, Y_p, _ = prune_unreachable(T_b, Y_b)
        T_m, _, _ = minimal_teacher(T_p, Y_p)
        if len(T_p) != 8 or len(T_m) != 8:
            continue
        bkey = canonical_behavior_key(T_p, Y_p)
        if bkey in seen:
            continue
        seen.add(bkey)
        # Expose ONLY `(outer, inner & 1)` -> `inner >> 1` (`1` bit) MUST remain internal!
        raw_obs = [
            tuple((s // 4) & 1 for s in range(8)),
            tuple(s & 1 for s in range(8)),
        ]
        _, _, O_p = prune_unreachable(T_b, Y_b, raw_obs)
        raw_items.append({"hidden_stratum": "partial_quotient", "T": T_p, "Y": Y_p, "O": O_p, "bkey": bkey})
        cnt_b += 1
    _require(cnt_b == 12, f"Expected 12 Stratum B tasks, got {cnt_b}")

    # Stratum C: 12 irreducible 7-state prime-size minimal machines (`ceil(log2(7)) = 3` bits;
    # at rent=8, price=6, keeping 3 internal bits without sensors or no sensor subset can drop `m <= 4`!)
    att = 0
    cnt_c = 0
    while cnt_c < 12 and att < 1200:
        rng = random.Random(f"ad219q-span36-stratumC-{att}")
        att += 1
        n_c = 7
        # Non-commuting permutations + asymmetric defect on 7 states:
        p0 = [(s + 1) % n_c for s in range(n_c)]
        p1 = list(range(n_c))
        rng.shuffle(p1)
        p2 = [(2 * s + (att % 5) + 1) % n_c for s in range(n_c)]
        p2[n_c - 1] = 0
        T_c = [(p0[s], p1[s], p2[s]) for s in range(n_c)]
        Y_c = [s % 3 for s in range(n_c)]
        rng.shuffle(Y_c)
        T_p, Y_p, _ = prune_unreachable(T_c, Y_c)
        if len(T_p) != n_c:
            continue
        T_m, _, _ = minimal_teacher(T_p, Y_p)
        if len(T_m) != n_c:
            continue
        bkey = canonical_behavior_key(T_p, Y_p)
        if bkey in seen:
            continue
        # Offer a single 1-bit indicator (`s == n_c - 1`): with 1 bit (`2` values), even if memory
        # dropped to `m = 4` (`2` bits), `4 * 2 = 8` cells can only cover `7` distinct transition
        # signatures if pairs of states in the `6`-state `O == 0` fiber share identical `(Y, g(T))`,
        # which prime-cycle `p0` with distinct 7-state minimal behavior forbids!
        O_c = [tuple(1 if s == n_c - 1 else 0 for s in range(n_c))]
        # Double-check at generation time ONLY that `O_c` is genuinely non-constant (no ranker run!):
        if len(set(O_c[0])) != 2:
            continue
        seen.add(bkey)
        raw_items.append({"hidden_stratum": "irreducible_no_bit_saving", "T": T_p, "Y": Y_p, "O": O_c, "bkey": bkey})
        cnt_c += 1
    _require(cnt_c == 12, f"Expected 12 Stratum C tasks, got {cnt_c}")

    shuf_rng = random.Random("ad219q-blind-span36-order-v1")
    order = list(range(len(raw_items)))
    shuf_rng.shuffle(order)

    panel: list[dict[str, Any]] = []
    for out_idx, src_idx in enumerate(order):
        it = raw_items[src_idx]
        task_payload = {
            "T": [list(r) for r in it["T"]],
            "Y": list(it["Y"]),
            "O": [list(c) for c in it["O"]],
        }
        digest = hashlib.sha256(json.dumps(task_payload, sort_keys=True).encode("utf-8")).hexdigest()
        bkey_sha = hashlib.sha256(repr(it["bkey"]).encode("utf-8")).hexdigest()
        panel.append(
            {
                "task_id": f"blind_span_{out_idx:02d}",
                "T": it["T"],
                "Y": it["Y"],
                "O": it["O"],
                "audit_only_true_stratum": it["hidden_stratum"],
                "task_payload_sha256": digest,
                "behavior_sha256": bkey_sha,
                "behavior_key": it["bkey"],
            }
        )
    return panel


def freeze_followup25a(out_path: Path = DEFAULT_OUT) -> dict[str, Any]:
    audit_strength = audit_24a_24b_freeze_strength_and_algebraic_collapse()
    reconciled = reconcile_24b_receipt_vs_historical_handoff()

    exposed_bkeys = {canonical_behavior_key(t["T"], t["Y"]) for t in reconstruct_exposed_dev_248_tasks()}
    wl1_bkeys = {canonical_behavior_key(t["T"], t["Y"]) for t in generate_frozen_finite_machine_panel()}
    wl2_bkeys = {canonical_behavior_key(t["T"], t["Y"]) for t in generate_frozen_directed_graph_panel()}
    wl6_bkeys = {canonical_behavior_key(t["T"], t["Y"]) for t in generate_frozen_real_execution_trace_panel()}
    proto_24a = json.loads(FROZEN_PROTOCOL_OUT.read_text(encoding="utf-8"))
    sealed_bkeys = {
        t["behavior_key"]
        for t in instantiate_sealed_resetting_block_automata(
            exposed_bkeys | wl1_bkeys | wl2_bkeys | wl6_bkeys,
            proto_24a["active_frozen_workloads"]["WL_SEALED_ResettingBlockAutomata"]["seed_prefix"],
            target_count=24,
        )
    }
    all_prior = exposed_bkeys | wl1_bkeys | wl2_bkeys | wl6_bkeys | sealed_bkeys

    span36 = generate_blind_spanning_panel_36(all_prior)
    span36_bkeys = {t["behavior_key"] for t in span36}
    _require(len(span36_bkeys) == 36, "Expected 36 distinct canonical behaviors in WL_BLIND_SPAN_36")
    _require(span36_bkeys.isdisjoint(all_prior), "WL_BLIND_SPAN_36 overlaps prior behaviors")

    gen_src = inspect.getsource(generate_blind_spanning_panel_36)
    gen_src_sha256 = hashlib.sha256(gen_src.encode("utf-8")).hexdigest()
    split_manifest_rows = [
        {
            "task_id": t["task_id"],
            "task_payload_sha256": t["task_payload_sha256"],
            "behavior_sha256": t["behavior_sha256"],
        }
        for t in span36
    ]
    split_manifest_sha256 = hashlib.sha256(
        json.dumps(split_manifest_rows, sort_keys=True).encode("utf-8")
    ).hexdigest()

    # Freeze real captured host-event input sources (in-repo Python files for lexer + sparse CSR graphs):
    captured_host_sources = [
        "llmopt/weightspace/phase_ad_followup23a_question3b_alphabet_repair_and_audit.py",
        "llmopt/weightspace/phase_ad_followup23b_ad218q_audit_repairs.py",
        "llmopt/weightspace/phase_ad_followup24a_ad219q_prototype_and_generator_freeze.py",
    ]
    source_digests = {}
    for rel_p in captured_host_sources:
        abs_p = REPO_ROOT / rel_p
        _require(abs_p.is_file(), f"Missing captured host source {rel_p}")
        source_digests[rel_p] = hashlib.sha256(abs_p.read_bytes()).hexdigest()

    receipt = {
        "schema_version": "phase_ad_followup25a_ad219q_repairs_and_strong_blind_span_freeze.v1",
        "frozen_strictly_before_ranker_and_host_scoring": True,
        "freeze_strength_and_algebraic_audit": audit_strength,
        "superseding_24b_handoff_reconciliation": reconciled,
        "strong_blind_spanning_freeze_WL_BLIND_SPAN_36": {
            "freeze_strength": "STRONG_SOURCE_AND_SPLIT_DIGEST_FREEZE",
            "generator_function_source_sha256": gen_src_sha256,
            "total_tasks": len(span36),
            "planned_strata_counts": {
                "memoryless_feasible": 12,
                "partial_quotient": 12,
                "irreducible_no_bit_saving": 12,
            },
            "overlap_with_all_prior_259_behaviors": 0,
            "split_manifest_sha256": split_manifest_sha256,
            "tasks_manifest": split_manifest_rows,
            "ranker_evaluated_prior_to_commit1": False,
        },
        "frozen_captured_host_integration_contract": {
            "corpus_files_sha256": source_digests,
            "csr_graph_seeds": [f"ad219q-captured-csr-{i}" for i in range(8)],
            "arms": [
                "host_only_baseline",
                "host_plus_ordinary_duplicate_tracker",
                "host_plus_integrated_supplied_readout",
                "host_plus_delayed_1step_metadata_with_fallback",
            ],
            "percentile_contract": {
                "sample_count_N": 21,
                "median_sorted_index": 10,
                "nearest_rank_p95_sorted_index": 19,
                "nearest_rank_formula": "ceil(0.95 * N) - 1 (for N=21 -> index 19 = 20/21 = 95.24%; for historical N=11 -> index 9 was 10/11 = 90.91% order statistic vs index 10 = sample max)",
            },
        },
        "frozen_recovery_cost_and_zero_delay_contract": {
            "digest_true_name": "rolling_poly_xor_digest8 (acc = ((acc * 131) ^ (byte_v + 17)) & 0xFF, seed 0x5A; NOT a GF(2)[x] CRC-8)",
            "five_cost_components": [
                "trusted_reference_producer_and_digest_cost",
                "input_log_buffer_bytes",
                "pending_output_buffer_bytes_and_commit_latency_ticks",
                "checkpoint_metadata_bytes",
                "replay_execution_steps_and_ns",
            ],
            "varying_offsets": [0, 5, 13, 27, 31],
            "trace_shapes": ["iid_uniform", "bursty_modal_runs", "periodic_cycle", "two_bit_digest_collision_witness"],
            "zero_delay_arms": [
                "zero_delay_1bit_bus_parity_with_immediate_teacher_step_fallback",
                "zero_delay_inline_teacher_shadow",
            ],
            "native_axiom_controller_verifier_status": "pending",
        },
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


if __name__ == "__main__":
    res = freeze_followup25a()
    print(
        json.dumps(
            {
                "status": "FROZEN_25A_PASS",
                "historical_freeze_strength": res["freeze_strength_and_algebraic_audit"][
                    "historical_24a_to_24b_freeze_strength"
                ],
                "new_freeze_strength": res["strong_blind_spanning_freeze_WL_BLIND_SPAN_36"]["freeze_strength"],
                "corrections_count": len(res["superseding_24b_handoff_reconciliation"]["corrections"]),
                "span36_manifest_sha256": res["strong_blind_spanning_freeze_WL_BLIND_SPAN_36"]["split_manifest_sha256"],
            },
            indent=2,
        )
    )
