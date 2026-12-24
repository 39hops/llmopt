"""Phase AD Follow-Up 15a — Stage-1 AD2.14-Q Prefix-Transducer Archive Freeze & Backward Finite-Horizon Minimization Audit.

Committed as Chronological Commit 1 on `feat/phase-ad214q-verification-and-ad215q` STRICTLY
BEFORE implementing Stage-2 post-freeze transfer objectives (`Item 2`) or selecting/implementing
`AD2.15-Q` long-horizon monitor/nonlocal objectives (`Item 5`).

Implements Item 1 and the Stage-1 archive freeze of Item 2 (`Carbon_AD214Q.md`):
  1. Reconstructs the `7,112` distinct `AD2.13-Q` teachers from the `7,130`-row syntax pool and
     verifies exact SHA-256 digests and zero-based -> `7,130`-row ID mappings (`ids`, `bank`).
  2. Independently implements general backward finite-horizon Myhill–Nerode minimization
     (`minimize_finite_horizon`) for both terminal-only objectives (`emits=None`) and Mealy
     arc-emitting prefix transducers (`emits=prefix_stream`), containing zero network-specific
     operations.
  3. Independently verifies ALL layer state counts (`k = 0..9`, including terminal states at
     `k = 9`) against raw suffix equivalence across all `7,112` networks on the Stage-1
     machines (`stream`, `final`, `ever`, `last4` = `284,480` layer checks).
  4. Explicitly separates:
       - Live work-register bits (`ceil(log2(max_{0<=k<=9} W_k))`),
       - Theoretical fixed-width packed transition bits (`sum_{k=0}^8 3 * W_k * bit_length(R_{k+1}-1)`),
       - Serialized archive array/file bytes (`2,702,679` int16 entries = `5,433,810` raw array
         bytes vs `209,882,360` raw byte-bank bytes, excluding terminal maps/code), and
       - Offline compilation + suffix-check CPU wall time.
  5. Verifies the Network `170` (`old_id = 170`) `000` vs `012` collision (`729` common length-6
     suffixes identical at length 9 -> final-only `[1,3,6,8,8,8,8,8,8,3]` [peak 8, 3 bits] vs
     `0001 -> 2, 0121 -> 1` forcing streaming `[1,3,6,9,9,9,9,9,8,3]` [peak 9, 4 bits]),
     verifies `7,056` full-profile ties (`56` networks needing extra states at some layer, `32`
     increasing peak states), and proves directly on all `7,056` tied networks that attaching
     extra 2-bit transition output labels (`1,581 -> 2,130` median transition bits) to the
     final-only state partition deterministically emits every intermediate prefix output with
     zero extra live states (`0` arc-emission conflicts across `7,056 / 7,056` tied networks!).
  6. Writes the frozen prefix-transducer archive locally to untracked scratch
     (`logs/research_2026_12_23ad_q/_untracked_ad214q_stage1_archive.npz`) and locks its exact
     SHA-256 array digests in `phase_ad_followup15a_ad214q_stage1_archive_freeze0.json`.

Strict Scope Fence:
  - Contains ZERO definitions of Stage-2 post-freeze objectives or `AD2.15-Q` objectives.
  - Zero language modeling, transformer, attention, or MLX imports; zero built-in `hash()`.
"""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import time
from typing import Any

import numpy as np

from llmopt.weightspace.phase_ad_followup10_ad212q_cleanroom_replay_and_challenges import (
    PairwiseGateRichPool,
    WindowChallengerPool,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = REPO_ROOT / "logs" / "research_2026_12_23ad_q"
UNTRACKED_ARCHIVE_NPZ = OUT_DIR / "_untracked_ad214q_stage1_archive.npz"
RECEIPT_PATH = OUT_DIR / "phase_ad_followup15a_ad214q_stage1_archive_freeze0.json"

HORIZON_D = 9
EXPECTED_BANK_NPY_SHA256 = "061146dc12942dd95461a4a4f341b60b1ce47c16f4a572078880a6af970122e9"
EXPECTED_DEV_NPY_SHA256 = "868be6725623f61a6c84a515ce8691d2de915a7e9bec4629c1b8cfd66bf3b5fb"


def _npy_bytes_sha256(arr: np.ndarray) -> str:
    buf = io.BytesIO()
    np.save(buf, arr, allow_pickle=False)
    return hashlib.sha256(buf.getvalue()).hexdigest()


def _raw_bytes_sha256(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def length_offset_in_bank(length_k: int) -> int:
    """Start column in `bank` (`lengths 3..9`, `29,511` columns) for ternary words of `length_k >= 3`."""
    return (3**length_k - 27) // 2


def build_reference_prefix_sums(horizon: int = HORIZON_D) -> dict[int, np.ndarray]:
    cur = np.asarray([0], dtype=np.int8)
    ref: dict[int, np.ndarray] = {}
    for k in range(1, horizon + 1):
        cur = ((cur[:, None] + np.arange(3, dtype=np.int8)) % 3).ravel()
        ref[k] = cur.astype(np.int8)
    return ref


REF_PREFIX_SUMS = build_reference_prefix_sums(HORIZON_D)


def extract_prefix_stream_from_row(row_3_to_9: np.ndarray) -> dict[int, np.ndarray]:
    return {
        k: (
            REF_PREFIX_SUMS[k]
            if k <= 2
            else row_3_to_9[length_offset_in_bank(k) : length_offset_in_bank(k + 1)]
        )
        for k in range(1, HORIZON_D + 1)
    }


def expand_prefix_stream_to_horizon(
    stream_by_len: dict[int, np.ndarray], horizon: int = HORIZON_D
) -> np.ndarray:
    return np.stack(
        [np.repeat(stream_by_len[k], 3 ** (horizon - k)) for k in range(1, horizon + 1)],
        axis=0,
    ).astype(np.int8)


def minimize_finite_horizon(
    terminal_y: np.ndarray,
    prefix_emits: dict[int, np.ndarray] | None = None,
    horizon: int = HORIZON_D,
) -> tuple[list[int], list[tuple[np.ndarray, int]], np.ndarray, int, list[np.ndarray]]:
    """Exact backward Myhill–Nerode finite-horizon minimizer (`k = horizon .. 0`).

    Returns `(widths_0_to_D, transitions_0_to_Dm1, sorted_terminal_colors, packed_arc_bits, state_partitions_0_to_D)`.
    """
    colors, labels = np.unique(terminal_y, return_inverse=True)
    state = labels.ravel().astype(np.int32)
    assert len(state) == 3**horizon

    widths_rev: list[int] = [int(len(colors))]
    state_parts_rev: list[np.ndarray] = [state]
    transitions_rev: list[tuple[np.ndarray, int]] = []
    packed_bits = 0

    for k in range(horizon, 0, -1):
        succ_base = int(len(colors)) if k == horizon else widths_rev[-1]
        if prefix_emits is None or k == horizon:
            arc_tag = state
            radix = succ_base
        else:
            arc_tag = state + succ_base * np.asarray(prefix_emits[k], dtype=np.int32)
            radix = 3 * succ_base

        t0, t1, t2 = arc_tag.reshape(-1, 3).astype(np.int64).T
        triple_keys = (t0 * radix + t1) * radix + t2
        uniq_triples, next_state = np.unique(triple_keys, return_inverse=True)
        edges = np.stack(
            (
                uniq_triples // (radix * radix),
                (uniq_triples // radix) % radix,
                uniq_triples % radix,
            ),
            axis=1,
        ).astype(np.int32)
        transitions_rev.append((edges, succ_base))
        widths_rev.append(int(len(edges)))
        packed_bits += int(edges.size) * int(radix - 1).bit_length()
        state = next_state.astype(np.int32)
        state_parts_rev.append(state)

    assert widths_rev[-1] == 1
    return (
        widths_rev[::-1],
        transitions_rev[::-1],
        colors,
        packed_bits,
        state_parts_rev[::-1],
    )


def execute_compiled_transducer(
    transitions: list[tuple[np.ndarray, int]], colors: np.ndarray
) -> dict[int, np.ndarray]:
    state = np.zeros(1, dtype=np.int32)
    outputs: dict[int, np.ndarray] = {}
    n_layers = len(transitions)
    for k, (edges, succ_base) in enumerate(transitions, start=1):
        packed_arc = edges[state].ravel()
        state = packed_arc % succ_base
        outputs[k] = (packed_arc // succ_base).astype(np.int8) if k < n_layers else colors[state]
    return outputs


def pack_transducer_int16(transitions: list[tuple[np.ndarray, int]]) -> np.ndarray:
    return np.concatenate(
        [
            np.r_[np.int32(succ_base), np.int32(len(edges)), edges.ravel()]
            for edges, succ_base in transitions
        ]
    ).astype(np.int16)


def unpack_transducer_int16(
    packed: np.ndarray, horizon: int = HORIZON_D
) -> list[tuple[np.ndarray, int]]:
    transitions: list[tuple[np.ndarray, int]] = []
    cursor = 0
    for _ in range(horizon):
        succ_base = int(packed[cursor])
        n_states = int(packed[cursor + 1])
        cursor += 2
        edges = packed[cursor : cursor + 3 * n_states].reshape(n_states, 3).astype(np.int32)
        cursor += 3 * n_states
        transitions.append((edges, succ_base))
    assert cursor == len(packed)
    return transitions


def compute_stage1_dev_objectives(Y_expanded: np.ndarray, R_expanded: np.ndarray) -> dict[str, np.ndarray]:
    """Only the 3 Stage-1 initial/dev objectives (`final`, `ever`, `last4`)."""
    return {
        "final": Y_expanded[-1],
        "ever": np.any(Y_expanded != R_expanded, axis=0).astype(np.int8),
        "last4": (
            ((Y_expanded[-4].astype(np.int16) * 3 + Y_expanded[-3]) * 3 + Y_expanded[-2]) * 3
            + Y_expanded[-1]
        ),
    }


def raw_suffix_equivalence_widths_terminal(y_horizon: np.ndarray, horizon: int = HORIZON_D) -> list[int]:
    """Independent raw Myhill–Nerode suffix-table count at every depth `k = 0..horizon`
    (without backward triple recursion): reshapes `y_horizon` into `(3^k, 3^(horizon-k))`
    and counts distinct full suffix rows directly!
    """
    widths: list[int] = [1]  # At k=0, 1 prefix (empty string) -> 1 suffix function
    raw_bytes = np.ascontiguousarray(y_horizon).tobytes()
    item_sz = y_horizon.dtype.itemsize
    for k in range(1, horizon):
        n_pref = 3**k
        chunk_bytes = (3 ** (horizon - k)) * item_sz
        distinct = {
            raw_bytes[i * chunk_bytes : (i + 1) * chunk_bytes] for i in range(n_pref)
        }
        widths.append(len(distinct))
    widths.append(int(len(np.unique(y_horizon))))
    return widths


def raw_suffix_equivalence_widths_streaming(Y_expanded: np.ndarray, horizon: int = HORIZON_D) -> list[int]:
    """Independent raw suffix equivalence for Mealy prefix-stream transducers:
    Two prefixes `p, q` of length `k` are stream-equivalent iff for EVERY nonempty suffix
    `s` (`1 <= |s| <= horizon - k`), the future emitted outputs `(f(p + s[:1]), ..., f(p + s))`
    match identically! That equals equality of `Y_expanded[k:, prefix_block]` (`(horizon-k, 3^(horizon-k))`).
    """
    widths: list[int] = [1]
    for k in range(1, horizon):
        n_pref = 3**k
        future_slab = np.ascontiguousarray(
            Y_expanded[k:].reshape(horizon - k, n_pref, 3 ** (horizon - k)).transpose(1, 0, 2)
        )
        row_bytes = future_slab.shape[1] * future_slab.shape[2]
        buf = future_slab.tobytes()
        distinct = {buf[i * row_bytes : (i + 1) * row_bytes] for i in range(n_pref)}
        widths.append(len(distinct))
    widths.append(int(len(np.unique(Y_expanded[-1]))))
    return widths


def reconstruct_7112_bank() -> tuple[np.ndarray, np.ndarray, float]:
    t0 = time.perf_counter()
    grow = WindowChallengerPool()
    rich = PairwiseGateRichPool(grow)
    keep_ids: list[int] = []
    for grp in rich.lookup.values():
        seen_b: set[bytes] = set()
        for idx in grp:
            rb = rich.V[idx].tobytes()
            if rb not in seen_b:
                keep_ids.append(idx)
                seen_b.add(rb)
    ids_sorted = np.sort(np.asarray(keep_ids, dtype=np.int64))
    assert len(ids_sorted) == 7112
    bank = np.ascontiguousarray(rich.V[ids_sorted], dtype=np.int8)
    assert bank.shape == (7112, 29511)
    assert _npy_bytes_sha256(bank) == EXPECTED_BANK_NPY_SHA256
    return ids_sorted, bank, time.perf_counter() - t0


def run_stage1_archive_freeze_and_item1_audit() -> dict[str, Any]:
    t_all = time.perf_counter()
    ids_sorted, bank, bank_build_s = reconstruct_7112_bank()

    R_expanded = expand_prefix_stream_to_horizon(REF_PREFIX_SUMS, HORIZON_D)

    t_comp0 = time.perf_counter()
    packed_chunks: list[np.ndarray] = []
    offsets: list[int] = [0]
    dev_stats: list[list[int]] = []

    arc_label_sufficiency_tied_checked = 0
    arc_label_conflicts_on_tied = 0
    collision_witnesses_56: list[dict[str, Any]] = []

    for net_i in range(len(bank)):
        row = bank[net_i]
        s_map = extract_prefix_stream_from_row(row)
        w_str, T_str, C_str, bits_str, parts_str = minimize_finite_horizon(s_map[HORIZON_D], s_map)
        assert np.array_equal(C_str, [0, 1, 2])
        exec_out = execute_compiled_transducer(T_str, C_str)
        assert all(np.array_equal(exec_out[k], s_map[k]) for k in range(1, HORIZON_D + 1))

        packed = pack_transducer_int16(T_str)
        packed_chunks.append(packed)
        offsets.append(offsets[-1] + int(len(packed)))
        dev_stats.append([*w_str, bits_str])

        Y_exp = expand_prefix_stream_to_horizon(exec_out, HORIZON_D)
        d_objs = compute_stage1_dev_objectives(Y_exp, R_expanded)

        w_fin: list[int] = []
        parts_fin: list[np.ndarray] = []
        for o_name in ("final", "ever", "last4"):
            y_obj = d_objs[o_name]
            w_o, M_o, c_o, bits_o, p_o = minimize_finite_horizon(y_obj)
            assert np.array_equal(execute_compiled_transducer(M_o, c_o)[HORIZON_D], y_obj)
            dev_stats.append([*w_o, bits_o])
            if o_name == "final":
                w_fin = w_o
                parts_fin = p_o

        # Check full-profile tie vs streaming refinement (`7,056` tied vs `56` refined):
        if w_str == w_fin:
            arc_label_sufficiency_tied_checked += 1
            # Directly verify that on every layer `k = 0..7` (emitting at step `k+1 = 1..8`),
            # `parts_fin[k]` (length `3^k`) + input `x in {0,1,2}` uniquely determines `s_map[k+1]`!
            for k_step in range(1, HORIZON_D):
                # `parts_fin[k_step - 1]` has `3^(k_step - 1)` state IDs in `0..w_fin[k_step-1]-1`
                src_states = np.repeat(parts_fin[k_step - 1], 3)
                inputs_x = np.tile(np.arange(3, dtype=np.int32), 3 ** (k_step - 1))
                arc_ids = src_states * 3 + inputs_x
                emits_k = s_map[k_step]
                # All prefixes landing in the same `(src_state, input_x)` must emit the identical trit!
                lut = np.full(w_fin[k_step - 1] * 3, -1, dtype=np.int8)
                lut[arc_ids] = emits_k
                if not np.array_equal(lut[arc_ids], emits_k):
                    arc_label_conflicts_on_tied += 1
        else:
            # Extract minimal-depth prefix collision witness where `final` merges `p` and `q`
            # (`729` or `3^(9-depth)` common endings identical at step 9) while immediate next
            # emission differs!
            found_for_net = False
            for depth_p in range(2, 8):
                # `parts_fin[depth_p]` gives final-only state ID for all `3^depth_p` prefixes of length `depth_p`
                fin_ids = parts_fin[depth_p]
                emits_next3 = s_map[depth_p + 1].reshape(3**depth_p, 3)
                first_idx: dict[int, int] = {}
                for pref_idx in range(3**depth_p):
                    st_id = int(fin_ids[pref_idx])
                    prev_pref = first_idx.setdefault(st_id, pref_idx)
                    if prev_pref != pref_idx and not np.array_equal(
                        emits_next3[prev_pref], emits_next3[pref_idx]
                    ):
                        p_str = np.base_repr(prev_pref, 3).zfill(depth_p)
                        q_str = np.base_repr(pref_idx, 3).zfill(depth_p)
                        # Verify ALL `3^(9 - depth_p)` common endings produce identical length-9 outputs!
                        end_table = d_objs["final"].reshape(3**depth_p, 3 ** (HORIZON_D - depth_p))
                        assert np.array_equal(end_table[prev_pref], end_table[pref_idx])
                        collision_witnesses_56.append(
                            {
                                "row": net_i,
                                "old_7130_id": int(ids_sorted[net_i]),
                                "p": p_str,
                                "q": q_str,
                                "next_step_emissions_p_vs_q": [
                                    emits_next3[prev_pref].tolist(),
                                    emits_next3[pref_idx].tolist(),
                                ],
                                "common_endings_identical_at_len9": int(end_table.shape[1]),
                                "stream_widths": w_str,
                                "final_only_widths": w_fin,
                            }
                        )
                        found_for_net = True
                        break
                if found_for_net:
                    break
            assert found_for_net, f"Expected immediate emission witness on refined network {net_i}"

    compile_s = time.perf_counter() - t_comp0

    edges_all = np.concatenate(packed_chunks).astype(np.int16)
    offsets_arr = np.asarray(offsets, dtype=np.int64)
    dev_arr = np.asarray(dev_stats, dtype=np.int64).reshape(-1, 4, 11)
    assert dev_arr.shape == (7112, 4, 11)
    assert _npy_bytes_sha256(dev_arr) == EXPECTED_DEV_NPY_SHA256

    # Save frozen Stage-1 prefix-transducer archive locally (untracked binary .npz, SHA-locked in receipt):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(UNTRACKED_ARCHIVE_NPZ, edges=edges_all, offsets=offsets_arr)

    # Independent raw suffix-equivalence check across all `7,112 x 4 x 10 = 284,480` Stage-1 layer counts!
    t_suf0 = time.perf_counter()
    raw_suffix_checks = 0
    raw_suffix_mismatches = 0
    for net_i in range(len(bank)):
        s_map = extract_prefix_stream_from_row(bank[net_i])
        Y_exp = expand_prefix_stream_to_horizon(s_map, HORIZON_D)
        d_objs = compute_stage1_dev_objectives(Y_exp, R_expanded)

        w_raw_stream = raw_suffix_equivalence_widths_streaming(Y_exp, HORIZON_D)
        if w_raw_stream != dev_arr[net_i, 0, :10].tolist():
            raw_suffix_mismatches += 1
        raw_suffix_checks += 10

        for slot_idx, o_name in enumerate(("final", "ever", "last4"), start=1):
            w_raw_o = raw_suffix_equivalence_widths_terminal(d_objs[o_name], HORIZON_D)
            if w_raw_o != dev_arr[net_i, slot_idx, :10].tolist():
                raw_suffix_mismatches += 1
            raw_suffix_checks += 10

    raw_suffix_s = time.perf_counter() - t_suf0
    assert raw_suffix_checks == 284480 and raw_suffix_mismatches == 0

    # Verify exact Stage-1 numbers (`7,056` ties, `56` refined, `32` peak increases, Network `170` witness):
    assert arc_label_sufficiency_tied_checked == 7056
    assert arc_label_conflicts_on_tied == 0
    assert len(collision_witnesses_56) == 56

    stream_peaks = dev_arr[:, 0, :10].max(axis=1)
    final_peaks = dev_arr[:, 1, :10].max(axis=1)
    ever_peaks = dev_arr[:, 2, :10].max(axis=1)
    last4_peaks = dev_arr[:, 3, :10].max(axis=1)

    larger_peak_count = int((stream_peaks > final_peaks).sum())
    assert larger_peak_count == 32

    shortest_witness = min(collision_witnesses_56, key=lambda w: (len(w["p"]), w["row"]))
    assert shortest_witness["row"] == 170 and shortest_witness["old_7130_id"] == 170
    assert shortest_witness["p"] == "000" and shortest_witness["q"] == "012"
    assert shortest_witness["next_step_emissions_p_vs_q"] == [[0, 2, 1], [0, 1, 1]]
    assert shortest_witness["common_endings_identical_at_len9"] == 729
    assert shortest_witness["stream_widths"] == [1, 3, 6, 9, 9, 9, 9, 9, 8, 3]
    assert shortest_witness["final_only_widths"] == [1, 3, 6, 8, 8, 8, 8, 8, 8, 3]

    def _obj_summary(slot: int, peaks: np.ndarray) -> dict[str, Any]:
        med_peak = float(np.median(peaks))
        med_peak_int = int(round(med_peak))
        return {
            "median_peak_states": med_peak_int,
            "min_peak_states": int(peaks.min()),
            "max_peak_states": int(peaks.max()),
            "live_register_bits_at_median": int(med_peak_int - 1).bit_length(),
            "median_theoretical_packed_transition_bits": int(round(float(np.median(dev_arr[:, slot, 10])))),
        }

    return {
        "experiment": "phase_ad_followup15a_ad214q_stage1_archive_freeze",
        "chronological_stage": "STAGE1_FROZEN_BEFORE_POSTFREEZE_TRANSFER_AND_AD215Q_OBJECTIVES",
        "bank_7112_verification": {
            "distinct_teachers": int(len(bank)),
            "syntactic_source_rows": 7130,
            "ids_raw_sha256": _raw_bytes_sha256(ids_sorted),
            "ids_npy_sha256": _npy_bytes_sha256(ids_sorted),
            "bank_npy_sha256": _npy_bytes_sha256(bank),
            "expected_packet_bank_npy_sha256_matched": True,
        },
        "frozen_archive_digests": {
            "edges_int16_entries": int(len(edges_all)),
            "edges_raw_sha256": _raw_bytes_sha256(edges_all),
            "offsets_raw_sha256": _raw_bytes_sha256(offsets_arr),
            "dev_npy_sha256": _npy_bytes_sha256(dev_arr),
            "expected_packet_dev_npy_sha256_matched": True,
        },
        "raw_suffix_equivalence_audit": {
            "layer_points_checked_including_terminal_k9": raw_suffix_checks,
            "mismatches": raw_suffix_mismatches,
        },
        "storage_and_cost_separation": {
            "raw_7112x29511_byte_matrix_bytes": int(bank.nbytes),
            "frozen_archive_int16_edges_plus_offsets_array_bytes": int(edges_all.nbytes + offsets_arr.nbytes),
            "frozen_archive_npz_disk_bytes": int(UNTRACKED_ARCHIVE_NPZ.stat().st_size),
            "bank_reconstruction_wall_s": round(bank_build_s, 3),
            "stage1_archive_and_dev_compile_wall_s": round(compile_s, 3),
            "independent_raw_suffix_verification_wall_s": round(raw_suffix_s, 3),
        },
        "stage1_objective_state_and_transition_summaries": {
            "stream_prefix_transducer": _obj_summary(0, stream_peaks),
            "final_trit_only": _obj_summary(1, final_peaks),
            "ever_differed_from_ref": _obj_summary(2, ever_peaks),
            "last_four_trits_joint": _obj_summary(3, last4_peaks),
        },
        "streaming_vs_final_only_collision_analysis": {
            "full_layer_width_profile_ties_of_7112": arc_label_sufficiency_tied_checked,
            "arc_emission_conflicts_on_7056_tied_networks": arc_label_conflicts_on_tied,
            "extra_transition_labels_suffice_without_extra_states_on_7056": True,
            "networks_needing_more_states_at_some_layer": len(collision_witnesses_56),
            "networks_needing_larger_peak_state_count": larger_peak_count,
            "network_170_shortest_collision_witness": shortest_witness,
        },
        "total_wall_s": round(time.perf_counter() - t_all, 3),
    }


def main() -> None:
    payload = run_stage1_archive_freeze_and_item1_audit()
    RECEIPT_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "receipt": str(RECEIPT_PATH.relative_to(REPO_ROOT)),
                "wall_s": payload["total_wall_s"],
                "edges_int16_entries": payload["frozen_archive_digests"]["edges_int16_entries"],
                "raw_suffix_checks": payload["raw_suffix_equivalence_audit"]["layer_points_checked_including_terminal_k9"],
                "ties_7056": payload["streaming_vs_final_only_collision_analysis"]["full_layer_width_profile_ties_of_7112"],
                "net170_bit_jump": [
                    int(max(payload["streaming_vs_final_only_collision_analysis"]["network_170_shortest_collision_witness"]["final_only_widths"]) - 1).bit_length(),
                    int(max(payload["streaming_vs_final_only_collision_analysis"]["network_170_shortest_collision_witness"]["stream_widths"]) - 1).bit_length(),
                ],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
