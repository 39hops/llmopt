"""Phase AD Follow-Up 15b — Post-Freeze Archive-Only Transfer Compiler & Suffix Audit (`AD2.14-Q` Item 2).

STRICT ISOLATION GUARANTEE:
  - This module has ZERO imports of any teacher generator or raw bank builder and contains
    zero file access to any raw response matrix.
  - It reads ONLY the Stage-1 frozen prefix-transducer archive (`UNTRACKED_ARCHIVE_NPZ`),
    verifies its `edges` and `offsets` SHA-256 digests against Commit-1's frozen receipt
    (`phase_ad_followup15a_ad214q_stage1_archive_freeze0.json`), and compiles the 5
    human-specified post-freeze objectives (`first`, `odd`, `returned`, `flip`, `turns`).
  - Explicitly framed as recompilation of human-supplied specifications from a complete
    frozen prefix-response transducer archive (no goal inference from labels is claimed).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time
from typing import Any

import numpy as np

from llmopt.weightspace.phase_ad_followup15a_ad214q_stage1_archive_freeze import (
    HORIZON_D,
    OUT_DIR,
    RECEIPT_PATH as STAGE1_FREEZE_RECEIPT_PATH,
    REF_PREFIX_SUMS,
    REPO_ROOT,
    UNTRACKED_ARCHIVE_NPZ,
    compute_stage1_dev_objectives,
    execute_compiled_transducer,
    expand_prefix_stream_to_horizon,
    minimize_finite_horizon,
    raw_suffix_equivalence_widths_terminal,
    unpack_transducer_int16,
)


UNTRACKED_TRANSFER_NPZ = OUT_DIR / "_untracked_ad214q_stage2_transfer.npz"
RECEIPT_PATH = OUT_DIR / "phase_ad_followup15b_ad214q_archive_only_transfer0.json"

ALL_EIGHT_OBJECTIVES: tuple[str, ...] = (
    "final",
    "ever",
    "last4",
    "first",
    "odd",
    "returned",
    "flip",
    "turns",
)


def _raw_sha256(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def compute_postfreeze_human_objectives(
    Y_expanded: np.ndarray, R_expanded: np.ndarray, rev_perm: np.ndarray
) -> dict[str, np.ndarray]:
    """Five post-freeze human-supplied stream/counterfactual specifications."""
    departed = Y_expanded != R_expanded
    dep_count = departed.sum(axis=0)
    rev_flip = Y_expanded[-1] != Y_expanded[-1, rev_perm]
    return {
        "first": np.where(dep_count > 0, departed.argmax(axis=0) + 1, 0).astype(np.int8),
        "odd": (dep_count % 2).astype(np.int8),
        "returned": (np.any(departed[:-1], axis=0) & (~departed[-1])).astype(np.int8),
        "flip": rev_flip.astype(np.int8),
        "turns": (Y_expanded[:-1] != Y_expanded[1:]).sum(axis=0).astype(np.int8),
    }


def run_archive_only_transfer_and_audit() -> dict[str, Any]:
    t0 = time.perf_counter()
    assert STAGE1_FREEZE_RECEIPT_PATH.is_file(), "Stage-1 Commit-1 freeze receipt missing!"
    stage1_rec = json.loads(STAGE1_FREEZE_RECEIPT_PATH.read_text(encoding="utf-8"))
    assert UNTRACKED_ARCHIVE_NPZ.is_file(), "Frozen archive .npz missing; run Stage-1 first!"

    arch = np.load(UNTRACKED_ARCHIVE_NPZ)
    edges = arch["edges"]
    offsets = arch["offsets"]
    assert _raw_sha256(edges) == stage1_rec["frozen_archive_digests"]["edges_raw_sha256"]
    assert _raw_sha256(offsets) == stage1_rec["frozen_archive_digests"]["offsets_raw_sha256"]

    n_nets = int(len(offsets) - 1)
    assert n_nets == 7112

    rev_perm = np.arange(3**HORIZON_D, dtype=np.int32).reshape((3,) * HORIZON_D).T.ravel()
    R_expanded = expand_prefix_stream_to_horizon(REF_PREFIX_SUMS, HORIZON_D)
    base_colors = np.arange(3, dtype=np.int8)

    sample_12_words = np.random.default_rng(13400).choice(3**HORIZON_D, size=12, replace=False)
    rng_shuf = np.random.default_rng(354125)
    shuffle_subset = set(int(x) for x in rng_shuf.choice(n_nets, size=256, replace=False))

    goal_class_dicts: dict[str, dict[bytes, int]] = {k: {} for k in ALL_EIGHT_OBJECTIVES}
    joint_final_turns_set: set[tuple[int, int]] = set()
    goal_ids_rows: list[list[int]] = []
    metrics_rows: list[list[int]] = []
    later_stats_rows: list[list[int]] = []
    shuffle_control_rows: list[list[int]] = []

    raw_suffix_checks_later = 0
    raw_suffix_mismatches_later = 0
    flip_exceeds_final_peak_count = 0
    orig_peaks_on_256: dict[str, list[int]] = {"final": [], "odd": [], "flip": []}
    shuf_peaks_on_256: dict[str, list[int]] = {"final": [], "odd": [], "flip": []}
    shuf_final_strictly_larger_count = 0

    for i in range(n_nets):
        T_net = unpack_transducer_int16(edges[offsets[i] : offsets[i + 1]], HORIZON_D)
        Y_exp = expand_prefix_stream_to_horizon(
            execute_compiled_transducer(T_net, base_colors), HORIZON_D
        )
        all_data = compute_stage1_dev_objectives(Y_exp, R_expanded)
        later_data = compute_postfreeze_human_objectives(Y_exp, R_expanded, rev_perm)
        all_data.update(later_data)

        g_row: list[int] = []
        for k_name in ALL_EIGHT_OBJECTIVES:
            z_bytes = all_data[k_name].tobytes()
            g_map = goal_class_dicts[k_name]
            g_row.append(g_map.setdefault(z_bytes, len(g_map)))
        goal_ids_rows.append(g_row)
        joint_final_turns_set.add((g_row[0], g_row[7]))

        metrics_rows.append(
            [
                int(all_data["ever"].any()),
                int(all_data["flip"].any()),
                int(all_data["returned"].any()),
                int(all_data["odd"].sum()),
                int(all_data["flip"].sum()),
                int(all_data["final"][sample_12_words[0]]),
                *(int(v) for v in all_data["final"][sample_12_words]),
                *(int(all_data[k][sample_12_words[0]]) for k in ALL_EIGHT_OBJECTIVES[1:]),
            ]
        )

        w_final_raw = raw_suffix_equivalence_widths_terminal(all_data["final"], HORIZON_D)
        peak_final = max(w_final_raw)
        peak_later_map: dict[str, int] = {}

        for k_lat in ("first", "odd", "returned", "flip", "turns"):
            z_vec = later_data[k_lat]
            w_l, M_l, c_l, bits_l, _ = minimize_finite_horizon(z_vec)
            assert np.array_equal(execute_compiled_transducer(M_l, c_l)[HORIZON_D], z_vec)
            later_stats_rows.append([*w_l, bits_l])

            # Independent raw suffix-equivalence check at all 10 layers (including terminal k=9):
            w_raw_l = raw_suffix_equivalence_widths_terminal(z_vec, HORIZON_D)
            if w_raw_l != w_l:
                raw_suffix_mismatches_later += 1
            raw_suffix_checks_later += 10
            peak_later_map[k_lat] = max(w_l)

        if peak_later_map["flip"] > peak_final:
            flip_exceeds_final_peak_count += 1

        if i in shuffle_subset:
            orig_peaks_on_256["final"].append(peak_final)
            orig_peaks_on_256["odd"].append(peak_later_map["odd"])
            orig_peaks_on_256["flip"].append(peak_later_map["flip"])
            for k_sh in ("final", "odd", "flip"):
                z_perm = rng_shuf.permutation(all_data[k_sh])
                w_sh, _, _, bits_sh, _ = minimize_finite_horizon(z_perm)
                shuffle_control_rows.append([i, *w_sh, bits_sh])
                pk_sh = max(w_sh)
                shuf_peaks_on_256[k_sh].append(pk_sh)
                if k_sh == "final" and pk_sh > peak_final:
                    shuf_final_strictly_larger_count += 1

    goals_arr = np.asarray(goal_ids_rows, dtype=np.int64)
    metrics_arr = np.asarray(metrics_rows, dtype=np.int64)
    stats_arr = np.asarray(later_stats_rows, dtype=np.int64).reshape(-1, 5, 11)
    control_arr = np.asarray(shuffle_control_rows, dtype=np.int64).reshape(-1, 3, 12)

    np.savez(
        UNTRACKED_TRANSFER_NPZ,
        stats=stats_arr,
        goals=goals_arr,
        metrics=metrics_arr,
        indices=sample_12_words,
        control=control_arr,
    )

    distinct_classes_by_goal = {
        k_name: int(goals_arr[:, idx].max() + 1)
        for idx, k_name in enumerate(ALL_EIGHT_OBJECTIVES)
    }
    assert distinct_classes_by_goal == {
        "final": 6886,
        "ever": 3077,
        "last4": 7097,
        "first": 3083,
        "odd": 3712,
        "returned": 2269,
        "flip": 919,
        "turns": 4952,
    }
    assert len(joint_final_turns_set) == 7112
    assert raw_suffix_checks_later == 355600 and raw_suffix_mismatches_later == 0
    assert flip_exceeds_final_peak_count == 2748
    assert shuf_final_strictly_larger_count == 256

    later_summaries: dict[str, Any] = {}
    for slot_i, k_lat in enumerate(("first", "odd", "returned", "flip", "turns")):
        pks = stats_arr[:, slot_i, :10].max(axis=1)
        med_pk = int(round(float(np.median(pks))))
        later_summaries[k_lat] = {
            "median_peak_states": med_pk,
            "min_peak_states": int(pks.min()),
            "max_peak_states": int(pks.max()),
            "live_register_bits_at_median": int(med_pk - 1).bit_length(),
            "median_theoretical_packed_transition_bits": int(
                round(float(np.median(stats_arr[:, slot_i, 10])))
            ),
        }

    return {
        "experiment": "phase_ad_followup15b_ad214q_archive_only_transfer",
        "raw_bank_access_prohibited_and_unimported": True,
        "human_specifications_supplied_no_goal_inference_claimed": True,
        "verified_against_stage1_frozen_archive_digests": True,
        "word_objective_evaluations_checked_across_8_goals": int(n_nets * 8 * (3**HORIZON_D)),
        "total_layer_suffix_checks_stage1_plus_stage2": int(284480 + raw_suffix_checks_later),
        "stage2_layer_suffix_checks": raw_suffix_checks_later,
        "stage2_layer_suffix_mismatches": raw_suffix_mismatches_later,
        "distinct_objective_classes_of_7112": distinct_classes_by_goal,
        "joint_final_and_turns_distinct_pairs_of_7112": len(joint_final_turns_set),
        "joint_final_and_turns_injective_on_7112": len(joint_final_turns_set) == 7112,
        "binary_reversal_exceeds_3way_final_peak_states_count": flip_exceeds_final_peak_count,
        "postfreeze_objective_state_and_transition_summaries": later_summaries,
        "frequency_preserving_256_network_shuffle_controls": {
            "networks_tested": 256,
            "shuffled_final_strictly_larger_than_original_of_256": shuf_final_strictly_larger_count,
            "original_median_peak_states_subset256": {
                k: float(np.median(v)) for k, v in orig_peaks_on_256.items()
            },
            "shuffled_median_peak_states_subset256": {
                k: float(np.median(v)) for k, v in shuf_peaks_on_256.items()
            },
        },
        "transfer_arrays_digests": {
            "stats_raw_sha256": _raw_sha256(stats_arr),
            "goals_raw_sha256": _raw_sha256(goals_arr),
            "metrics_raw_sha256": _raw_sha256(metrics_arr),
        },
        "wall_s": round(time.perf_counter() - t0, 3),
    }


def main() -> None:
    payload = run_archive_only_transfer_and_audit()
    RECEIPT_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "receipt": str(RECEIPT_PATH.relative_to(REPO_ROOT)),
                "wall_s": payload["wall_s"],
                "joint_final_turns": payload["joint_final_and_turns_distinct_pairs_of_7112"],
                "flip_gt_final": payload["binary_reversal_exceeds_3way_final_peak_states_count"],
                "shuffled_medians": payload["frequency_preserving_256_network_shuffle_controls"]["shuffled_median_peak_states_subset256"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
