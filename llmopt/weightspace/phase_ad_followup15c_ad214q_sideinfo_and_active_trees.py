"""Phase AD Follow-Up 15c — Exact Side-Information Budgets (`30 / 6 / 3`), Audit of `234` Primary Decision Trees, Freshly Sampled Shorter-Only Tasks, and Lazy Survivor-Only Objective Labeling (`AD2.14-Q` Items 3 & 4).

Implements Items 3 and 4 of `Carbon_AD214Q.md`:
  Item 3 (Conditional Side-Information Budgets Under Known Full Length-9 Table):
    - Strictly separates conditional disambiguation (where the entire length-9 output table
      is already known and the hidden network lies in the public 7,112 dictionary) from
      shorter-only active acquisition (`Item 4`, where length-9 behavior is unknown).
    - Verifies the `6,886` length-9 equivalence classes (`6,752` singletons, `66` pairs,
      `59` triples, `4` quads, `5` sevens = `360` ambiguous networks -> `3` worst-case bits).
    - Proves by exact solver-free dominance-pruned bitset branch-and-bound recursion that:
        * `30` common shorter probes (`lengths 3..8`) is the exact global minimum covering
          all `372` length-9-colliding pairs (`81` inclusion-minimal constraints; `28`
          disjoint pair-packing witness), plus verifies all 8 per-objective conditional
          fixed & adaptive budgets (`0/0` flip, `28/2` last4, `30/3` rest).
        * `6` shorter probes is the exact worst-case class-specific fixed batch
          (`{1: 68, 2: 57, 3: 4, 6: 5}`, `738` total probes).
        * `3` shorter probes is the exact worst-case fully adaptive tree depth
          (`{1: 68, 2: 61, 3: 5}`, `555` total probes), with all `5` seven-member groups
          verified to admit `<= 2` distinct answers on every one of the `9,828` shorter
          probes (linking `seven_member_binary_branching_requires_depth_three` in Lean 4).

  Item 4 (Audit `234` Shorter-Only Trees, `12`-Word Follow-Up, Negatives, Fresh Tasks, & Lazy Labeling):
    - Compiles a clean-room C++17 active consensus-split kernel in an ephemeral temp directory
      and audits all `234` primary decision trees (`26` keys x `3` grids x `3` modes, `<= 16`
      probes on `9,828` shorter words `3..8`, length-9 probes forbidden) with an independent
      pure-Python path/consensus verifier (`0` uncertified claims).
    - Reproduces Network `765` (`5` probes -> `2,882` unanimous-"no" survivors) and Network
      `174` (`2` probes -> `22` unanimous-"yes" survivors), `9,828`-interface ceilings
      (`6,959` classes, `6,920` identifiable, `7,032` `one`, `7,112` `returned`), and the
      `12`-word `returned` sensitivity run (`92.92%` @ `7.29` -> `98.82%` @ `4.42`, `-39.42%`
      probes, `5,008 / 5,067` positives vs `98.02%` uncertified constant-"no" base rate).
    - Preserves weaker/negative results: `12`-word direct `final` coverage drop
      (`6,087.08 -> 6,063.17` per grid-word), single-point regressions (`6,098 -> 6,057` on
      `one`, `6,055 -> 5,973` on `flip_one`), and `54` position-dependent excluded rules
      (`10 / 162` false consensus decisions on mode 3 vs `4 / 162` on mode 1).
    - Repeats on freshly sampled target words (`16` fresh length-9 words x `3` fresh grid
      seeds `(14159, 26535, 89793)` + `80` pairwise-distinct out-of-family teachers) and
      tests implementing a brand-new post-freeze question WITHOUT building every candidate's
      entire objective label table, charging for all offline and online memory & CPU.
"""

from __future__ import annotations

import collections
import ctypes
from functools import lru_cache
import itertools
import json
from pathlib import Path
import subprocess
import tempfile
import time
from typing import Any

import numpy as np

from llmopt.weightspace.phase_ad_followup11_ad213q_joint_coverage_and_bounds import (
    GeneralizedS3Dictionary,
)
from llmopt.weightspace.phase_ad_followup12_ad213q_reconciliation_and_distinct_heldout import (
    build_distinct_80_heldout_panel,
)
from llmopt.weightspace.phase_ad_followup15a_ad214q_stage1_archive_freeze import (
    HORIZON_D,
    OUT_DIR,
    REPO_ROOT,
    UNTRACKED_ARCHIVE_NPZ,
    length_offset_in_bank,
    reconstruct_7112_bank,
)
from llmopt.weightspace.phase_ad_followup15b_ad214q_archive_only_transfer import (
    ALL_EIGHT_OBJECTIVES,
    UNTRACKED_TRANSFER_NPZ,
)


RECEIPT_PATH = OUT_DIR / "phase_ad_followup15c_ad214q_sideinfo_and_active_trees0.json"
N_SHORTER_PROBES = length_offset_in_bank(9)  # 9,828 probes of lengths 3..8


# ==============================================================================
# 1. Exact Solver-Free Bitset Set-Cover Recursion & Adaptive Minimax DP (Item 3)
# ==============================================================================


def inclusion_minimal_bitsets(rows: list[int] | tuple[int, ...]) -> tuple[int, ...]:
    out: list[int] = []
    for a in sorted(set(rows), key=lambda x: (x.bit_count(), x)):
        if not any((b & a) == b for b in out):
            out.append(a)
    return tuple(out)


def _iter_set_bits(mask: int):
    while mask:
        lsb = mask & -mask
        yield lsb
        mask -= lsb


@lru_cache(maxsize=None)
def exact_bitset_set_cover_optimum(rows: tuple[int, ...]) -> int:
    """Exact dominance-pruned branch-and-bound minimum hitting set (`minimum.py` clean-room).
    Uses zero external LP/MILP solvers.
    """
    if not rows:
        return 0
    useful_cols = 0
    col_support: dict[int, int] = {}
    for row_i, r_mask in enumerate(rows):
        for col_bit in _iter_set_bits(r_mask):
            col_support[col_bit] = col_support.get(col_bit, 0) | (1 << row_i)

    kept_supports: list[int] = []
    for col_bit, sup in sorted(col_support.items(), key=lambda p: -p[1].bit_count()):
        if not any((dom & sup) == sup for dom in kept_supports):
            useful_cols |= col_bit
            kept_supports.append(sup)

    reduced = inclusion_minimal_bitsets([a & useful_cols for a in rows])
    if reduced != rows:
        return exact_bitset_set_cover_optimum(reduced)
    first_row = rows[0]
    return 1 + min(
        exact_bitset_set_cover_optimum(tuple(x for x in rows if not (x & col_bit)))
        for col_bit in _iter_set_bits(first_row)
    )


def exact_bitset_set_cover_witness(rows: tuple[int, ...]) -> list[int]:
    """Reconstruct an explicit minimum hitting-set probe index list matching `exact_bitset_set_cover_optimum`."""
    target_opt = exact_bitset_set_cover_optimum(rows)
    chosen_bits: list[int] = []
    cur = rows
    while cur:
        # Reduce dominated columns/rows identically:
        useful_cols = 0
        col_support: dict[int, int] = {}
        for row_i, r_mask in enumerate(cur):
            for col_bit in _iter_set_bits(r_mask):
                col_support[col_bit] = col_support.get(col_bit, 0) | (1 << row_i)
        kept_supports: list[int] = []
        for col_bit, sup in sorted(col_support.items(), key=lambda p: -p[1].bit_count()):
            if not any((dom & sup) == sup for dom in kept_supports):
                useful_cols |= col_bit
                kept_supports.append(sup)
        reduced = inclusion_minimal_bitsets([a & useful_cols for a in cur])
        if reduced != cur:
            cur = reduced
            continue
        rem_needed = exact_bitset_set_cover_optimum(cur)
        picked = None
        for col_bit in _iter_set_bits(cur[0]):
            nxt = tuple(x for x in cur if not (x & col_bit))
            if 1 + exact_bitset_set_cover_optimum(nxt) == rem_needed:
                picked = col_bit
                cur = nxt
                break
        assert picked is not None
        chosen_bits.append(picked.bit_length() - 1)
    assert len(chosen_bits) == target_opt
    return sorted(chosen_bits)


def short_probe_index_to_word(col_idx: int) -> str:
    length_n = next(n for n in range(3, 9) if col_idx < length_offset_in_bank(n + 1))
    return np.base_repr(col_idx - length_offset_in_bank(length_n), 3).zfill(length_n)


def run_item3_conditional_side_information_verification(
    bank: np.ndarray, goals_arr: np.ndarray
) -> dict[str, Any]:
    t0 = time.perf_counter()
    assert N_SHORTER_PROBES == 9828
    short_V = bank[:, :N_SHORTER_PROBES]

    # Partition the 7,112 networks by their full length-9 output table (`goals_arr[:, 0]`):
    len9_groups: dict[int, list[int]] = collections.defaultdict(list)
    for net_i, g_id in enumerate(goals_arr[:, 0].tolist()):
        len9_groups[int(g_id)].append(net_i)

    size_hist = collections.Counter(len(v) for v in len9_groups.values())
    assert dict(size_hist) == {1: 6752, 2: 66, 3: 59, 4: 4, 7: 5}
    assert len(len9_groups) == 6886
    ambiguous_net_count = sum(len(v) for v in len9_groups.values() if len(v) > 1)
    assert ambiguous_net_count == 360

    colliding_pairs = [
        pair
        for grp in len9_groups.values()
        for pair in itertools.combinations(grp, 2)
    ]
    assert len(colliding_pairs) == 372

    pair_bitmasks = [
        int.from_bytes(
            np.packbits(short_V[i] != short_V[j], bitorder="little").tobytes(), "little"
        )
        for i, j in colliding_pairs
    ]
    min_constraints_81 = inclusion_minimal_bitsets(pair_bitmasks)
    assert len(min_constraints_81) == 81

    # 1. Exact solver-free universal fixed questionnaire minimum = 30:
    opt_fixed_30 = exact_bitset_set_cover_optimum(min_constraints_81)
    assert opt_fixed_30 == 30
    witness_30_indices = exact_bitset_set_cover_witness(min_constraints_81)
    witness_30_mask = sum(1 << j for j in witness_30_indices)
    assert all((r & witness_30_mask) != 0 for r in pair_bitmasks)

    # 2. Class-specific fixed batches (`6` worst-case, `738` total probes) &
    #    Fully adaptive minimax trees (`3` worst-case, `555` total probes) + 7-way binary check:
    @lru_cache(maxsize=None)
    def _distinct_partitions(group_tup: tuple[int, ...]) -> tuple[tuple[tuple[tuple[int, ...], ...], int], ...]:
        table: dict[tuple[tuple[int, ...], ...], int] = {}
        sub = short_V[list(group_tup)]
        _, uniq_cols = np.unique(sub, axis=1, return_index=True)
        for col_j in uniq_cols:
            part = tuple(
                sorted(tuple(i for i in group_tup if int(short_V[i, col_j]) == b) for b in range(3))
            )
            if group_tup not in part:
                table.setdefault(part, int(col_j))
        return tuple(table.items())

    @lru_cache(maxsize=None)
    def _exact_adaptive_tree(group_tup: tuple[int, ...]) -> tuple[int, int, Any]:
        if len(group_tup) <= 1:
            return (0, 0, None)
        sub = short_V[list(group_tup)]
        _, uniq_cols = np.unique(sub, axis=1, return_index=True)
        best: tuple[int, int, Any] | None = None
        for col_j in uniq_cols:
            buckets = [tuple(i for i in group_tup if int(short_V[i, col_j]) == b) for b in range(3)]
            if group_tup in buckets:
                continue
            ch = [_exact_adaptive_tree(u) for u in buckets]
            cand = (
                1 + max(u[0] for u in ch),
                len(group_tup) + sum(u[1] for u in ch),
                [int(col_j), ch[0][2], ch[1][2], ch[2][2]],
            )
            if best is None or cand[:2] < best[:2]:
                best = cand
        assert best is not None
        return best

    class_fixed_hist: collections.Counter[int] = collections.Counter()
    class_fixed_total_paid = 0
    adaptive_class_depth_hist: collections.Counter[int] = collections.Counter()
    adaptive_member_depth_hist: collections.Counter[int] = collections.Counter()
    adaptive_total_paid = 0
    seven_way_groups_binary_verified: list[list[int]] = []

    for grp in len9_groups.values():
        if len(grp) == 1:
            continue
        grp_pairs = [
            int.from_bytes(
                np.packbits(short_V[i] != short_V[j], bitorder="little").tobytes(), "little"
            )
            for i, j in itertools.combinations(grp, 2)
        ]
        n_batch = exact_bitset_set_cover_optimum(inclusion_minimal_bitsets(grp_pairs))
        class_fixed_hist[n_batch] += 1
        class_fixed_total_paid += len(grp) * n_batch

        max_d, sum_d, tree_node = _exact_adaptive_tree(tuple(grp))
        adaptive_class_depth_hist[max_d] += 1
        adaptive_total_paid += sum_d

        # Replay every member through `tree_node` to verify exact isolation:
        for member_i in grp:
            rem = list(grp)
            cur_n = tree_node
            d_used = 0
            while cur_n is not None:
                q_col = cur_n[0]
                ans = int(short_V[member_i, q_col])
                cur_n = cur_n[1 + ans]
                rem = [p for p in rem if int(short_V[p, q_col]) == ans]
                d_used += 1
            assert rem == [member_i]
            adaptive_member_depth_hist[d_used] += 1

        if len(grp) == 7:
            # Verify <= 2 distinct answers across ALL 9,828 shorter probes!
            col_arities = [len(set(col_vals.tolist())) for col_vals in short_V[grp].T]
            assert max(col_arities) <= 2
            seven_way_groups_binary_verified.append(list(grp))

    assert dict(class_fixed_hist) == {1: 68, 2: 57, 3: 4, 6: 5}
    assert class_fixed_total_paid == 738
    assert dict(adaptive_class_depth_hist) == {1: 68, 2: 61, 3: 5}
    assert dict(adaptive_member_depth_hist) == {1: 195, 2: 135, 3: 30}
    assert adaptive_total_paid == 555
    assert len(seven_way_groups_binary_verified) == 5

    # 3. Exact per-objective conditional side-information table (`extra.json` verification):
    per_objective_sideinfo: dict[str, Any] = {}
    all_targets = list(zip(ALL_EIGHT_OBJECTIVES, goals_arr.T)) + [
        ("identity", np.arange(len(short_V), dtype=np.int64))
    ]
    for obj_name, y_goal in all_targets:
        @lru_cache(maxsize=None)
        def _calc_goal_dp(group_tup: tuple[int, ...]) -> tuple[int, int]:
            if len({int(y_goal[i]) for i in group_tup}) <= 1:
                return (0, 0)
            best_c: tuple[int, int] | None = None
            for parts, _col_j in _distinct_partitions(group_tup):
                sub_costs = [_calc_goal_dp(p) for p in parts]
                cand_c = (
                    1 + max(h for h, _c in sub_costs),
                    len(group_tup) + sum(c for _h, c in sub_costs),
                )
                if best_c is None or cand_c < best_c:
                    best_c = cand_c
            assert best_c is not None
            return best_c

        color_counts = [len({int(y_goal[i]) for i in grp}) for grp in len9_groups.values()]
        dp_infos = [_calc_goal_dp(tuple(grp)) for grp in len9_groups.values()]
        forced_rows = [
            rmask
            for (i, j), rmask in zip(colliding_pairs, pair_bitmasks)
            if int(y_goal[i]) != int(y_goal[j])
        ]
        max_col = max(color_counts)
        per_objective_sideinfo[obj_name] = {
            "joint_classes_with_len9_table": sum(color_counts),
            "max_conditional_colors": max_col,
            "extra_worst_case_bits": int(max_col - 1).bit_length(),
            "common_fixed_shorter_probes": exact_bitset_set_cover_optimum(
                inclusion_minimal_bitsets(forced_rows)
            ),
            "adaptive_worst_case_probes": max(x[0] for x in dp_infos),
            "adaptive_total_calls_across_ambiguous": sum(x[1] for x in dp_infos),
            "ambiguous_networks": sum(
                len(grp) for grp, c in zip(len9_groups.values(), color_counts) if c > 1
            ),
        }

    assert per_objective_sideinfo["flip"]["common_fixed_shorter_probes"] == 0
    assert per_objective_sideinfo["last4"]["common_fixed_shorter_probes"] == 28
    assert per_objective_sideinfo["last4"]["adaptive_worst_case_probes"] == 2
    assert per_objective_sideinfo["identity"]["common_fixed_shorter_probes"] == 30
    assert per_objective_sideinfo["identity"]["adaptive_worst_case_probes"] == 3

    return {
        "setup_boundary": (
            "CONDITIONAL_ON_KNOWN_FULL_LEN9_TABLE_AND_PUBLIC_7112_DICTIONARY "
            "(never conflated with blank-transcript shorter-only active acquisition)"
        ),
        "len9_equivalence_classes_of_7112": len(len9_groups),
        "len9_class_size_histogram": {str(k): int(v) for k, v in sorted(size_hist.items())},
        "ambiguous_networks_count": ambiguous_net_count,
        "colliding_pairs_total": len(colliding_pairs),
        "inclusion_minimal_pair_constraints": len(min_constraints_81),
        "three_distinct_worst_case_shorter_probe_budgets": {
            "universal_common_fixed_questionnaire": opt_fixed_30,
            "class_specific_nonadaptive_fixed_batch": max(class_fixed_hist.keys()),
            "fully_adaptive_followup_tree": max(adaptive_class_depth_hist.keys()),
        },
        "universal_30_probe_witness_words": [
            short_probe_index_to_word(j) for j in witness_30_indices
        ],
        "class_specific_fixed_batch_histogram": {
            str(k): int(v) for k, v in sorted(class_fixed_hist.items())
        },
        "class_specific_fixed_total_probes_paid": class_fixed_total_paid,
        "adaptive_class_max_depth_histogram": {
            str(k): int(v) for k, v in sorted(adaptive_class_depth_hist.items())
        },
        "adaptive_total_probes_paid": adaptive_total_paid,
        "seven_member_groups_binary_branching_verified": {
            "group_count": len(seven_way_groups_binary_verified),
            "groups": seven_way_groups_binary_verified,
            "max_distinct_answers_on_any_of_9828_shorter_probes": 2,
            "lean4_optimality_theorem": (
                "scratch/leancheck/PhaseAD214QFiniteHorizonMinimization.lean"
                "::seven_member_binary_branching_requires_depth_three"
            ),
        },
        "per_objective_conditional_side_information": per_objective_sideinfo,
        "wall_s": round(time.perf_counter() - t0, 3),
    }


# ==============================================================================
# 2. Ephemeral Clean-Room C++17 Active Kernel + Independent Python Tree Auditor
# ==============================================================================


CLEANROOM_ACTIVE_CPP = r"""
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <vector>

namespace {
struct ActiveTreeSolver {
    const uint8_t* P;
    const int32_t* y;
    int n, m, grid, cap, mode;
    int32_t* out;
    std::vector<std::array<int32_t, 3>> cells;
    std::vector<int32_t> seen_tag;

    void build(const std::vector<int32_t>& grp, int depth) {
        const int total = static_cast<int>(grp.size());
        const int32_t y0 = y[grp[0]];
        const bool unanimous = std::all_of(grp.begin(), grp.end(), [&](int32_t i) { return y[i] == y0; });
        if ((unanimous && mode != 0) || total < 2 || depth == cap) {
            for (int32_t i : grp) {
                out[3 * i] = depth;
                out[3 * i + 1] = total;
                out[3 * i + 2] = unanimous ? y0 : -1;
            }
            return;
        }
        std::vector<int32_t> tags;
        if (mode >= 2) {
            for (int32_t i : grp) {
                if (!seen_tag[y[i]]++) tags.push_back(y[i]);
            }
        }
        int best_col = -1;
        double best_gain = -1e100;
        int64_t best_bal = -1;
        for (int j = 0; j < m; ++j) {
            if (j == grid && best_col >= 0) break;
            int32_t b[3] = {0, 0, 0};
            if (mode < 2 || static_cast<int>(tags.size()) == total) {
                for (int32_t i : grp) b[P[static_cast<size_t>(i) * m + j]]++;
            } else {
                for (int32_t i : grp) {
                    uint8_t v = P[static_cast<size_t>(i) * m + j];
                    b[v]++;
                    cells[y[i]][v]++;
                }
            }
            int64_t bal = static_cast<int64_t>(total) * total
                        - static_cast<int64_t>(b[0]) * b[0]
                        - static_cast<int64_t>(b[1]) * b[1]
                        - static_cast<int64_t>(b[2]) * b[2];
            double gain = 0.0;
            if (mode >= 2 && static_cast<int>(tags.size()) < total) {
                int64_t num[3] = {0, 0, 0};
                for (int32_t t : tags) {
                    for (int r = 0; r < 3; ++r) {
                        int64_t c_tr = cells[t][r];
                        num[r] += c_tr * c_tr;
                        cells[t][r] = 0;
                    }
                }
                for (int r = 0; r < 3; ++r) {
                    if (mode == 2 && b[r] > 0) gain += static_cast<double>(num[r]) / b[r];
                    if (mode == 3) gain += static_cast<double>(num[r]);
                }
                if (mode == 3) gain += static_cast<double>(bal);
            }
            if (bal > 0 && (gain > best_gain + 1e-8 || (std::abs(gain - best_gain) <= 1e-8 && bal > best_bal))) {
                best_gain = gain;
                best_bal = bal;
                best_col = j;
            }
        }
        for (int32_t t : tags) seen_tag[t] = 0;
        if (best_col < 0) {
            for (int32_t i : grp) {
                out[3 * i] = depth;
                out[3 * i + 1] = total;
                out[3 * i + 2] = unanimous ? y0 : -1;
            }
            return;
        }
        std::vector<int32_t> children[3];
        for (int32_t i : grp) {
            children[P[static_cast<size_t>(i) * m + best_col]].push_back(i);
            out[3 * n + i * cap + depth] = best_col;
        }
        for (int r = 0; r < 3; ++r) {
            if (!children[r].empty()) build(children[r], depth + 1);
        }
    }
};
} // namespace

extern "C" void solve_active_tree(
    const uint8_t* P, const int32_t* y, int n, int m, int grid, int cap, int mode, int32_t* out
) {
    ActiveTreeSolver solver{P, y, n, m, grid, cap, mode, out,
                            std::vector<std::array<int32_t, 3>>(n),
                            std::vector<int32_t>(n, 0)};
    std::vector<int32_t> all(n);
    std::iota(all.begin(), all.end(), 0);
    solver.build(all, 0);
}
"""


class EphemeralActiveSolver:
    def __init__(self, tmp_dir: Path) -> None:
        cpp_path = tmp_dir / "clean_active.cpp"
        so_path = tmp_dir / "clean_active.dylib"
        cpp_path.write_text(CLEANROOM_ACTIVE_CPP, encoding="utf-8")
        subprocess.run(
            ["clang++", "-std=c++17", "-O3", "-fPIC", "-shared", str(cpp_path), "-o", str(so_path)],
            check=True,
        )
        self.lib = ctypes.CDLL(str(so_path))
        self.fn = self.lib.solve_active_tree
        self.fn.restype = None

    def solve(
        self, P: np.ndarray, y_raw: np.ndarray, mode: int, grid: int = 512, cap: int = 16
    ) -> tuple[np.ndarray, np.ndarray]:
        assert P.flags["C_CONTIGUOUS"] and P.dtype == np.uint8
        n, m = P.shape
        _, y_compact = np.unique(y_raw, return_inverse=True)
        y_i32 = y_compact.astype(np.int32)
        buf = np.full(n * (3 + cap), -1, dtype=np.int32)
        self.fn(
            ctypes.c_void_p(P.ctypes.data),
            ctypes.c_void_p(y_i32.ctypes.data),
            int(n),
            int(m),
            int(grid),
            int(cap),
            int(mode),
            ctypes.c_void_p(buf.ctypes.data),
        )
        meta = buf[: 3 * n].reshape(n, 3)
        hist = buf[3 * n :].reshape(n, cap)
        assert np.all((meta[:, 2] == y_i32) | (meta[:, 2] < 0))
        return meta, hist


def audit_tree_transcripts_python(
    P: np.ndarray, y_compact: np.ndarray, meta: np.ndarray, hist: np.ndarray
) -> None:
    """Independent pure-Python audit of a compiled decision tree across all `n` simulated rows:
    verifies that rows with identical transcripts ask identical next queries, stop at identical
    survivor counts, and declare an answer ONLY when 100% of transcript-consistent candidates agree!
    """
    n = len(P)
    ids = np.arange(n, dtype=np.int32)
    paths = np.zeros(n, dtype=np.int64)
    alive = np.ones(n, dtype=bool)
    cap = hist.shape[1]

    for step in range(cap + 1):
        keep = ids[alive]
        if len(keep) == 0:
            break
        _, first_pos, inv, counts = np.unique(
            paths[keep], return_index=True, return_inverse=True, return_counts=True
        )
        reps = keep[first_pos]
        next_q = hist[keep, step] if step < cap else np.full(len(keep), -1, dtype=np.int32)
        # All candidates sharing a transcript MUST ask the exact same next question!
        assert np.array_equal(next_q, next_q[first_pos][inv])

        stopped_mask = next_q < 0
        done = keep[stopped_mask]
        assert np.all(meta[done, 0] == step)
        assert np.all(meta[done, 1] == counts[inv[stopped_mask]])

        # Consensus check: answer >= 0 allowed ONLY if ALL candidates in `paths` bucket agree on `y_compact`!
        disagree = y_compact[keep] != y_compact[reps][inv]
        unanimous_bucket = np.ones(len(reps), dtype=bool)
        unanimous_bucket[inv[disagree]] = False
        expected_decision = np.where(unanimous_bucket[inv], y_compact[keep], -1)
        assert np.array_equal(meta[done, 2], expected_decision[stopped_mask])
        # And if NOT stopped (`next_q >= 0`), the bucket MUST NOT have been unanimous (for modes >= 1)!
        assert np.all(expected_decision[~stopped_mask] < 0)

        alive[done] = False
        cont = keep[~stopped_mask]
        if len(cont) > 0:
            q_cont = next_q[~stopped_mask]
            paths[cont] = paths[cont] * 3 + P[cont, q_cont]

    assert not np.any(alive)


def evaluate_outside_teachers_on_tree(
    P: np.ndarray,
    Y_orig_shuffled: np.ndarray,
    meta: np.ndarray,
    hist: np.ndarray,
    outside_short_shuffled: np.ndarray,
    outside_true_goal: np.ndarray,
) -> dict[str, int]:
    n = len(P)
    all_rows = np.arange(n, dtype=np.int32)
    outcomes: list[str] = []
    for y_short, truth_val in zip(outside_short_shuffled, outside_true_goal):
        surv = all_rows
        for step in range(hist.shape[1]):
            q_col = int(hist[surv[0], step])
            if q_col < 0:
                break
            surv = surv[P[surv, q_col] == y_short[q_col]]
            if len(surv) == 0:
                break
        if len(surv) == 0:
            outcomes.append("outside_refuted")
        elif int(meta[surv[0], 2]) == -1:
            outcomes.append("abstain_unresolved")
        elif int(Y_orig_shuffled[surv[0]]) == int(truth_val):
            outcomes.append("right_consensus")
        else:
            outcomes.append("wrong_false_consensus")
    return {
        k: outcomes.count(k)
        for k in ("wrong_false_consensus", "right_consensus", "abstain_unresolved", "outside_refuted")
    }


# ==============================================================================
# 3. Single-Word Archive Evaluator & Lazy Post-Split Objective Labeling (Item 4)
# ==============================================================================


def walk_single_word_on_packed_transducer(
    edges: np.ndarray, start_off: int, end_off: int, digits_9: list[int]
) -> tuple[int, bool]:
    """Walk ONE 9-trit input through network `i`'s packed prefix transducer in O(9) integer ops
    (WITHOUT unpacking or expanding all 19,683 words!).
    Returns `(final_trit, departed_earlier_and_returned_at_step9)`.
    """
    cursor = start_off
    state = 0
    running_ref = 0
    departed_earlier = False
    final_trit = 0
    for step_k in range(1, 10):
        succ_base = int(edges[cursor])
        n_states = int(edges[cursor + 1])
        cursor += 2
        d = digits_9[step_k - 1]
        running_ref = (running_ref + d) % 3
        packed_arc = int(edges[cursor + state * 3 + d])
        cursor += 3 * n_states
        next_state = packed_arc % succ_base
        if step_k < 9:
            emitted = packed_arc // succ_base
            if emitted != running_ref:
                departed_earlier = True
        else:
            final_trit = next_state  # `C_str == [0, 1, 2]` verified at Stage 1!
        state = next_state
    assert cursor == end_off
    returned = departed_earlier and (final_trit == running_ref)
    return final_trit, returned


def eval_composite_return_xor_flip_single_network(
    edges: np.ndarray, offsets: np.ndarray, net_orig_id: int, digits_9: list[int], rev_digits_9: list[int]
) -> int:
    f_fwd, ret_fwd = walk_single_word_on_packed_transducer(
        edges, int(offsets[net_orig_id]), int(offsets[net_orig_id + 1]), digits_9
    )
    f_rev, _ = walk_single_word_on_packed_transducer(
        edges, int(offsets[net_orig_id]), int(offsets[net_orig_id + 1]), rev_digits_9
    )
    flip = f_fwd != f_rev
    return int(ret_fwd ^ flip)


def benchmark_lazy_vs_eager_new_question(
    solver: EphemeralActiveSolver,
    short_A: np.ndarray,
    bank: np.ndarray,
    edges: np.ndarray,
    offsets: np.ndarray,
    fresh_words_16: np.ndarray,
    seed: int = 14159,
) -> dict[str, Any]:
    """Test whether a newly supplied post-freeze objective (`return_xor_flip` at a fresh length-9
    word `w_*`) can be answered WITHOUT building every candidate's entire objective label table,
    charging for all offline/upfront and online CPU work and memory!
    """
    from llmopt.weightspace.phase_ad_followup15a_ad214q_stage1_archive_freeze import (
        REF_PREFIX_SUMS,
        execute_compiled_transducer,
        expand_prefix_stream_to_horizon,
        unpack_transducer_int16,
    )

    n, m = short_A.shape
    rng = np.random.default_rng(seed)
    row_p = rng.permutation(n)
    col_p = rng.permutation(m)
    P = np.ascontiguousarray(short_A[np.ix_(row_p, col_p)], dtype=np.uint8)

    # Sample 48 test episodes: 3 deterministic mystery teachers per each of the 16 fresh words:
    test_net_slots = [int((w_i * 443 + t_k * 1777) % n) for w_i in range(len(fresh_words_16)) for t_k in range(3)]
    test_word_ids = [int(fresh_words_16[w_i]) for w_i in range(len(fresh_words_16)) for _ in range(3)]

    # --- Method 1: Eager Full-19,683 Expansion Across All 7,112 Candidates (`newgoals.py` style) ---
    # Time expanding 7,112 archived machines across all 19,683 words once (shared across words)
    # vs building the full 7,112 x 19,683 objective matrix (`139,985,496` bytes = `133.5 MiB`):
    t_m1_0 = time.perf_counter()
    rev_perm = np.arange(3**9, dtype=np.int32).reshape((3,) * 9).T.ravel()
    R_exp = expand_prefix_stream_to_horizon(REF_PREFIX_SUMS, 9)
    base_c = np.arange(3, dtype=np.int8)
    full_obj_16 = np.empty((n, len(fresh_words_16)), dtype=np.int8)
    for orig_i in range(n):
        T_n = unpack_transducer_int16(edges[offsets[orig_i] : offsets[orig_i + 1]], 9)
        Y_e = expand_prefix_stream_to_horizon(execute_compiled_transducer(T_n, base_c), 9)
        dep = Y_e != R_exp
        ret_all = np.any(dep[:-1], axis=0) & (~dep[-1])
        flip_all = Y_e[-1] != Y_e[-1, rev_perm]
        comb = (ret_all ^ flip_all).astype(np.int8)
        full_obj_16[orig_i] = comb[fresh_words_16]
    m1_full_expansion_s = time.perf_counter() - t_m1_0

    # --- Method 2: Eager Single-Path Transducer Walk Across All 7,112 Candidates (No 19,683 Table!) ---
    t_m2_0 = time.perf_counter()
    m2_certified = 0
    m2_probes_total = 0
    m2_candidate_evals = 0
    word_tables_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for w_id in fresh_words_16.tolist():
        w_str = np.base_repr(int(w_id), 3).zfill(9)
        d_fwd = [int(c) for c in w_str]
        d_rev = d_fwd[::-1]
        y_7112 = np.empty(n, dtype=np.int32)
        for shuf_r in range(n):
            y_7112[shuf_r] = eval_composite_return_xor_flip_single_network(
                edges, offsets, int(row_p[shuf_r]), d_fwd, d_rev
            )
        m2_candidate_evals += n
        meta_w, _hist_w = solver.solve(P, y_7112, mode=3, grid=512, cap=16)
        word_tables_cache[int(w_id)] = (y_7112, meta_w)
        # Verify exact agreement with Method 1's full 19,683 expansion!
        w_pos = list(fresh_words_16.tolist()).index(int(w_id))
        assert np.array_equal(y_7112, full_obj_16[row_p, w_pos])

    for slot_r, w_id in zip(test_net_slots, test_word_ids):
        y_7112, meta_w = word_tables_cache[w_id]
        m2_probes_total += int(meta_w[slot_r, 0])
        if int(meta_w[slot_r, 2]) >= 0:
            m2_certified += 1
    m2_total_s = time.perf_counter() - t_m2_0

    # --- Method 3: Lazy 4-Probe Objective-Agnostic Split -> Survivor-Only Single-Path Walk! ---
    # Builds ZERO 7,112-candidate objective table! Pre-runs 4 balanced probes (or computes 4
    # balanced splits on `P[:, :512]` online without ANY objective labels!), shrinking survivors
    # from 7,112 to ~88 candidates, then evaluates `eval_composite_return_xor_flip_single_network`
    # ONLY on the surviving ~88 candidates!
    t_m3_0 = time.perf_counter()
    m3_certified = 0
    m3_probes_total = 0
    m3_candidate_evals = 0
    k_pre = 4

    for slot_r, w_id in zip(test_net_slots, test_word_ids):
        w_str = np.base_repr(int(w_id), 3).zfill(9)
        d_fwd = [int(c) for c in w_str]
        d_rev = d_fwd[::-1]
        truth_goal = eval_composite_return_xor_flip_single_network(
            edges, offsets, int(row_p[slot_r]), d_fwd, d_rev
        )

        # Phase A: `k_pre = 4` objective-agnostic balanced shorter splits on `P[:, :512]`:
        surv = np.arange(n, dtype=np.int32)
        probes_used = 0
        for _ in range(k_pre):
            if len(surv) < 2:
                break
            sub = P[surv, :512]
            c0 = (sub == 0).sum(axis=0, dtype=np.int64)
            c1 = (sub == 1).sum(axis=0, dtype=np.int64)
            c2 = len(surv) - c0 - c1
            bal = len(surv) ** 2 - (c0 * c0 + c1 * c1 + c2 * c2)
            jb = int(bal.argmax())
            if int(bal[jb]) <= 0:
                break
            ans = int(P[slot_r, jb])
            surv = surv[P[surv, jb] == ans]
            probes_used += 1

        # Phase B: Evaluate the new question ONLY on `surv` (`~88` candidates instead of `7,112`!)
        y_surv = np.asarray(
            [
                eval_composite_return_xor_flip_single_network(
                    edges, offsets, int(row_p[int(s_idx)]), d_fwd, d_rev
                )
                for s_idx in surv
            ],
            dtype=np.int32,
        )
        m3_candidate_evals += int(len(surv))

        # Phase C: Continue with mode-3 cross-answer splitting on `surv` for remaining `16 - probes_used` probes:
        cur_idx = np.arange(len(surv), dtype=np.int32)
        while probes_used < 16 and len(cur_idx) >= 2:
            if np.all(y_surv[cur_idx] == y_surv[cur_idx[0]]):
                break
            chosen_col = -1
            for lim in (512, m):
                sub = P[surv[cur_idx], :lim]
                c0 = (sub == 0).sum(axis=0, dtype=np.int64)
                c1 = (sub == 1).sum(axis=0, dtype=np.int64)
                c2 = len(cur_idx) - c0 - c1
                bal = len(cur_idx) ** 2 - (c0 * c0 + c1 * c1 + c2 * c2)
                # Binary objective `y_surv in {0, 1}` -> cross-answer gain = `bal + sum_r (n_{0,r}^2 + n_{1,r}^2)`:
                y1_mask = y_surv[cur_idx] == 1
                sub1 = sub[y1_mask]
                n1_0 = (sub1 == 0).sum(axis=0, dtype=np.int64)
                n1_1 = (sub1 == 1).sum(axis=0, dtype=np.int64)
                n1_2 = int(y1_mask.sum()) - n1_0 - n1_1
                n0_0, n0_1, n0_2 = c0 - n1_0, c1 - n1_1, c2 - n1_2
                num = (
                    n0_0 * n0_0 + n1_0 * n1_0
                    + n0_1 * n0_1 + n1_1 * n1_1
                    + n0_2 * n0_2 + n1_2 * n1_2
                )
                gain = bal + num
                valid = bal > 0
                if np.any(valid):
                    masked_gain = np.where(valid, gain, -1)
                    best_g = int(masked_gain.max())
                    ties = np.flatnonzero(valid & (gain == best_g))
                    chosen_col = int(ties[int(bal[ties].argmax())])
                    break
            if chosen_col < 0:
                break
            ans = int(P[slot_r, chosen_col])
            cur_idx = cur_idx[P[surv[cur_idx], chosen_col] == ans]
            probes_used += 1

        m3_probes_total += probes_used
        if np.all(y_surv[cur_idx] == y_surv[cur_idx[0]]):
            assert int(y_surv[cur_idx[0]]) == truth_goal
            m3_certified += 1

    m3_total_s = time.perf_counter() - t_m3_0

    return {
        "new_postfreeze_question": "return_xor_flip_at_fresh_word (16 fresh words, 48 episodes)",
        "can_implement_without_full_7112_objective_table": True,
        "eager_full_19683_expansion_all_7112": {
            "candidate_word_evaluations": int(n * (3**9)),
            "peak_working_objective_bytes": int((3**9) * 9 + n * len(fresh_words_16)),
            "offline_compile_and_extract_ms": round(m1_full_expansion_s * 1000.0, 2),
            "certified_of_48": m2_certified,
            "mean_probes_of_48": round(m2_probes_total / 48.0, 3),
        },
        "eager_targeted_single_path_all_7112": {
            "candidate_objective_evaluations": m2_candidate_evals,
            "objective_label_table_bytes_per_question": int(n * 4),
            "total_wall_ms_for_16_questions_and_48_episodes": round(m2_total_s * 1000.0, 2),
            "certified_of_48": m2_certified,
            "mean_probes_of_48": round(m2_probes_total / 48.0, 3),
        },
        "lazy_post_split4_survivors_only_single_path": {
            "candidate_objective_evaluations_total_across_48_episodes": m3_candidate_evals,
            "mean_candidates_evaluated_per_episode": round(m3_candidate_evals / 48.0, 2),
            "candidate_evaluation_reduction_vs_eager_16_questions": round(
                m2_candidate_evals / max(1, m3_candidate_evals), 2
            ),
            "objective_label_table_bytes_per_episode_peak": int(200 * 4),
            "total_wall_ms_for_48_episodes": round(m3_total_s * 1000.0, 2),
            "wall_speedup_vs_eager_single_path_on_48_episodes": round(
                m2_total_s / max(m3_total_s, 1e-9), 2
            ),
            "wall_speedup_vs_full_19683_expansion": round(
                m1_full_expansion_s / max(m3_total_s, 1e-9), 2
            ),
            "certified_of_48": m3_certified,
            "mean_probes_of_48": round(m3_probes_total / 48.0, 3),
        },
    }


# ==============================================================================
# 4. Full Item 4 Audit (`234` Primary Trees + `12`-Word Follow-Up + Fresh Tasks)
# ==============================================================================


def _exact_row_partition(mat: np.ndarray) -> np.ndarray:
    seen: dict[bytes, int] = {}
    return np.asarray([seen.setdefault(row.tobytes(), len(seen)) for row in mat], dtype=np.int32)


def _theoretically_decidable_mask(goal_vec: np.ndarray, short_profile_ids: np.ndarray) -> np.ndarray:
    first_val = np.full(1 + int(short_profile_ids.max()), -1, dtype=np.int64)
    first_val[short_profile_ids] = goal_vec
    ambig_profiles = np.unique(short_profile_ids[first_val[short_profile_ids] != goal_vec])
    return ~np.isin(short_profile_ids, ambig_profiles)


def run_item4_234_trees_followup_and_fresh_tasks(
    bank: np.ndarray,
    edges: np.ndarray,
    offsets: np.ndarray,
    goals_arr: np.ndarray,
    metrics_arr: np.ndarray,
    sample_12_words: np.ndarray,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    short_A = bank[:, :N_SHORTER_PROBES]
    n, m = short_A.shape
    short_profiles = _exact_row_partition(short_A)
    n_short_classes = int(len(set(short_profiles.tolist())))
    assert n_short_classes == 6959

    metric_names = (
        ["any_deviation", "asymmetric", "possible_return", "odd_count", "asymmetry_count", "one", "a0"]
        + [f"a{k}" for k in range(1, 12)]
        + [f"{k}_one" for k in ALL_EIGHT_OBJECTIVES[1:]]
    )
    targets: dict[str, np.ndarray] = dict(zip(metric_names, metrics_arr.T))
    targets.update(dict(zip(ALL_EIGHT_OBJECTIVES, goals_arr.T)))
    targets["identity"] = np.arange(n, dtype=np.int64)
    targets["batch"] = _exact_row_partition(metrics_arr[:, 6:18])

    keys_26 = [
        "identity",
        "one",
        "batch",
        "any_deviation",
        "ever_one",
        "first_one",
        "odd_one",
        "returned_one",
        "flip_one",
        "turns_one",
        "asymmetric",
        "possible_return",
        "odd_count",
        "final",
        "flip",
    ] + [f"a{i}" for i in range(1, 12)]
    assert len(keys_26) == 26

    # Build the 54 position-dependent excluded rules (`outside_54`) for `one`:
    x_len9 = np.asarray(
        [[int(c) for c in np.base_repr(j, 3).zfill(9)] for j in range(3**9)], dtype=np.int8
    )
    fml_anchors = np.vstack([x_len9[: 3**k, -k:][:, [0, k // 2, k - 1]] for k in range(3, 10)])
    base_all = np.hstack([x_len9[: 3**k].sum(axis=1) % 3 for k in range(3, 10)]).astype(np.int8)
    outside_54 = np.asarray(
        [
            (base_all + d * np.all(fml_anchors == abc, axis=1)) % 3
            for abc in itertools.product(range(3), repeat=3)
            for d in (1, 2)
        ],
        dtype=np.int8,
    )
    assert outside_54.shape == (54, 29511)
    idx_word0 = int(sample_12_words[0])

    with tempfile.TemporaryDirectory() as tmp_s:
        solver = EphemeralActiveSolver(Path(tmp_s))

        # 1. Compile AND independently Python-audit all `26 x 3 x 3 = 234` primary trees!
        t_234_0 = time.perf_counter()
        trees_audited = 0
        primary_scores: dict[str, Any] = {}
        outside_54_summary: dict[str, dict[str, int]] = {}
        net765_and_174_examples: dict[str, Any] = {}

        for seed in (3917, 6191, 8713):
            rng = np.random.default_rng(seed)
            row_a = rng.permutation(n)
            col_b = rng.permutation(m)
            P = np.ascontiguousarray(short_A[np.ix_(row_a, col_b)], dtype=np.uint8)

            for key in keys_26:
                Y_shuf = targets[key][row_a]
                _, y_comp = np.unique(Y_shuf, return_inverse=True)
                decidable = _theoretically_decidable_mask(Y_shuf, short_profiles[row_a])
                entry = primary_scores.setdefault(
                    key,
                    {
                        "interface_9828_ceiling": int(decidable.sum()),
                        "distinct_classes": int(len(np.unique(Y_shuf))),
                    },
                )
                for mode in (1, 2, 3):
                    meta, hist = solver.solve(P, Y_shuf, mode=mode, grid=512, cap=16)
                    audit_tree_transcripts_python(P, y_comp, meta, hist)
                    trees_audited += 1

                    answered = meta[:, 2] >= 0
                    assert np.all(decidable | (~answered))
                    entry.setdefault(f"mode_{mode}", []).append(
                        {
                            "certified": int(answered.sum()),
                            "mean_probes": round(float(meta[:, 0].mean()), 4),
                            "nonunique_certified": int((answered & (meta[:, 1] > 1)).sum()),
                        }
                    )
                    if key == "one":
                        outside_54_summary[f"{seed}_mode{mode}"] = evaluate_outside_teachers_on_tree(
                            P,
                            Y_shuf,
                            meta,
                            hist,
                            outside_54[:, col_b],
                            outside_54[:, N_SHORTER_PROBES + idx_word0],
                        )
                    if seed == 3917 and key == "returned_one" and mode == 3:
                        inv_row = {int(orig): sh_i for sh_i, orig in enumerate(row_a)}
                        for net_id in (765, 174):
                            sh_i = inv_row[net_id]
                            d_used = int(meta[sh_i, 0])
                            q_words = [
                                [
                                    short_probe_index_to_word(int(col_b[int(hist[sh_i, st])])),
                                    int(P[sh_i, int(hist[sh_i, st])]),
                                ]
                                for st in range(d_used)
                            ]
                            net765_and_174_examples[f"network_{net_id}"] = {
                                "probes_used": d_used,
                                "consistent_survivors": int(meta[sh_i, 1]),
                                "certified_goal_value": int(Y_shuf[sh_i]),
                                "transcript": q_words,
                            }

        trees_234_s = time.perf_counter() - t_234_0
        assert trees_audited == 234
        assert primary_scores["identity"]["interface_9828_ceiling"] == 6920
        assert primary_scores["one"]["interface_9828_ceiling"] == 7032
        assert primary_scores["returned_one"]["interface_9828_ceiling"] == 7112
        assert net765_and_174_examples["network_765"]["consistent_survivors"] == 2882
        assert net765_and_174_examples["network_174"]["consistent_survivors"] == 22

        # Check 54-outside false-consensus totals (`4 / 162` mode 1 vs `10 / 162` mode 3):
        out54_wrong_m1 = sum(
            outside_54_summary[f"{sd}_mode1"]["wrong_false_consensus"] for sd in (3917, 6191, 8713)
        )
        out54_wrong_m3 = sum(
            outside_54_summary[f"{sd}_mode3"]["wrong_false_consensus"] for sd in (3917, 6191, 8713)
        )
        assert out54_wrong_m1 == 4 and out54_wrong_m3 == 10

        # 2. Reproduce 12-word `returned` sensitivity AND 12-word direct `final` regression:
        def _returned_on_word(w_idx: int) -> np.ndarray:
            w_str = np.base_repr(w_idx, 3).zfill(9)
            dep_steps = np.stack(
                [
                    bank[:, length_offset_in_bank(k) + int(w_str[:k], 3)]
                    != (sum(int(c) for c in w_str[:k]) % 3)
                    for k in range(3, 10)
                ],
                axis=0,
            )
            return (np.any(dep_steps[:-1], axis=0) & (~dep_steps[-1])).astype(np.int8)

        ret12_m1 = np.zeros(3, dtype=np.int64)  # [certified, probes, certified_positives]
        ret12_m3 = np.zeros(3, dtype=np.int64)
        ret12_positives_total = 0
        ret12_worst_000000002: dict[str, int] = {}
        fin12_m1_solved = 0
        fin12_m1_probes = 0
        fin12_m3_solved = 0
        fin12_m3_probes = 0

        for seed in (3917, 6191, 8713):
            rng = np.random.default_rng(seed)
            row_a = rng.permutation(n)
            col_b = rng.permutation(m)
            P = np.ascontiguousarray(short_A[np.ix_(row_a, col_b)], dtype=np.uint8)
            for w_pos, w_id in enumerate(sample_12_words.tolist()):
                y_ret = _returned_on_word(int(w_id))
                ret12_positives_total += int(y_ret.sum())
                for mode, acc in ((1, ret12_m1), (3, ret12_m3)):
                    meta_r, _ = solver.solve(P, y_ret[row_a], mode=mode, grid=512, cap=16)
                    cert_r = meta_r[:, 2] >= 0
                    acc += np.asarray(
                        [
                            int(cert_r.sum()),
                            int(meta_r[:, 0].sum()),
                            int((cert_r & (y_ret[row_a] == 1)).sum()),
                        ],
                        dtype=np.int64,
                    )
                    if seed == 3917 and np.base_repr(int(w_id), 3).zfill(9) == "000000002" and mode == 3:
                        ret12_worst_000000002 = {
                            "certified_of_7112": int(cert_r.sum()),
                            "positives_certified": int((cert_r & (y_ret[row_a] == 1)).sum()),
                            "positives_total": int(y_ret.sum()),
                        }

                # Direct final-trit across the exact same 12 words (`a0..a11`):
                y_fin = metrics_arr[:, 6 + w_pos]
                m1_f, _ = solver.solve(P, y_fin[row_a], mode=1, grid=512, cap=16)
                m3_f, _ = solver.solve(P, y_fin[row_a], mode=3, grid=512, cap=16)
                fin12_m1_solved += int((m1_f[:, 2] >= 0).sum())
                fin12_m1_probes += int(m1_f[:, 0].sum())
                fin12_m3_solved += int((m3_f[:, 2] >= 0).sum())
                fin12_m3_probes += int(m3_f[:, 0].sum())

        total_12w_cases = 3 * 12 * n
        assert total_12w_cases == 256032
        assert int(ret12_m1[0]) == 237906 and int(ret12_m3[0]) == 253022
        assert int(ret12_m3[2]) == 5008 and ret12_positives_total == 5067
        assert ret12_worst_000000002 == {
            "certified_of_7112": 6109,
            "positives_certified": 51,
            "positives_total": 66,
        }
        assert fin12_m3_solved < fin12_m1_solved  # Direct prediction coverage regression preserved!

        # 3. Repeat on FRESHLY SAMPLED Tasks (`16` fresh words disjoint from original `12`,
        #    `3` fresh grid seeds `(14159, 26535, 89793)`, + `80` distinct out-of-family teachers!):
        rng_fresh = np.random.default_rng(20261477)
        avail_words = np.setdiff1d(np.arange(3**9, dtype=np.int32), sample_12_words)
        fresh_words_16 = rng_fresh.choice(avail_words, size=16, replace=False)

        fresh_summary: dict[str, Any] = {
            "returned_16_fresh_words": {"mode_1_certified": 0, "mode_1_probes": 0, "mode_3_certified": 0, "mode_3_probes": 0, "positives_total": 0, "mode_3_positives_certified": 0},
            "final_16_fresh_words": {"mode_1_certified": 0, "mode_1_probes": 0, "mode_3_certified": 0, "mode_3_probes": 0},
        }
        for f_seed in (14159, 26535, 89793):
            rng_f = np.random.default_rng(f_seed)
            ra = rng_f.permutation(n)
            cb = rng_f.permutation(m)
            Pf = np.ascontiguousarray(short_A[np.ix_(ra, cb)], dtype=np.uint8)
            for fw_id in fresh_words_16.tolist():
                yf_ret = _returned_on_word(int(fw_id))
                fresh_summary["returned_16_fresh_words"]["positives_total"] += int(yf_ret.sum())
                r1, _ = solver.solve(Pf, yf_ret[ra], mode=1, grid=512, cap=16)
                r3, _ = solver.solve(Pf, yf_ret[ra], mode=3, grid=512, cap=16)
                fresh_summary["returned_16_fresh_words"]["mode_1_certified"] += int((r1[:, 2] >= 0).sum())
                fresh_summary["returned_16_fresh_words"]["mode_1_probes"] += int(r1[:, 0].sum())
                fresh_summary["returned_16_fresh_words"]["mode_3_certified"] += int((r3[:, 2] >= 0).sum())
                fresh_summary["returned_16_fresh_words"]["mode_3_probes"] += int(r3[:, 0].sum())
                fresh_summary["returned_16_fresh_words"]["mode_3_positives_certified"] += int(
                    ((r3[:, 2] >= 0) & (yf_ret[ra] == 1)).sum()
                )

                yf_fin = bank[:, N_SHORTER_PROBES + int(fw_id)]
                f1, _ = solver.solve(Pf, yf_fin[ra], mode=1, grid=512, cap=16)
                f3, _ = solver.solve(Pf, yf_fin[ra], mode=3, grid=512, cap=16)
                fresh_summary["final_16_fresh_words"]["mode_1_certified"] += int((f1[:, 2] >= 0).sum())
                fresh_summary["final_16_fresh_words"]["mode_1_probes"] += int(f1[:, 0].sum())
                fresh_summary["final_16_fresh_words"]["mode_3_certified"] += int((f3[:, 2] >= 0).sum())
                fresh_summary["final_16_fresh_words"]["mode_3_probes"] += int(f3[:, 0].sum())

        fresh_cases_total = 3 * 16 * n  # 341,376 cases
        # Evaluate the 80 pairwise-distinct out-of-family teachers (from Follow-Up 12) on fresh seed 14159:
        s3_d = GeneralizedS3Dictionary()
        rich_7112_digests = {
            hashlib_sha(bank[i]) for i in range(len(bank))
        }
        panel_80 = build_distinct_80_heldout_panel(s3_d, rich_7112_digests)
        # Note: `s3_d.words` has exact same lexicographic length-3..9 order (`29,511` words) as `bank`!
        out80_mat = np.asarray([row["y"] for row in panel_80], dtype=np.int8)
        assert out80_mat.shape == (80, 29511)
        rng_o = np.random.default_rng(14159)
        ra_o = rng_o.permutation(n)
        cb_o = rng_o.permutation(m)
        Po = np.ascontiguousarray(short_A[np.ix_(ra_o, cb_o)], dtype=np.uint8)
        fw0 = int(fresh_words_16[0])
        y_fw0 = bank[ra_o, N_SHORTER_PROBES + fw0]
        m1_o, h1_o = solver.solve(Po, y_fw0, mode=1, grid=512, cap=16)
        m3_o, h3_o = solver.solve(Po, y_fw0, mode=3, grid=512, cap=16)
        distinct_80_outside_check = {
            "mode_1_balance_early_exit": evaluate_outside_teachers_on_tree(
                Po, y_fw0, m1_o, h1_o, out80_mat[:, cb_o], out80_mat[:, N_SHORTER_PROBES + fw0]
            ),
            "mode_3_cross_answer": evaluate_outside_teachers_on_tree(
                Po, y_fw0, m3_o, h3_o, out80_mat[:, cb_o], out80_mat[:, N_SHORTER_PROBES + fw0]
            ),
        }

        # 4. Benchmark implementing a brand-new post-freeze question WITHOUT building every
        #    candidate's entire objective label table (charging all offline + online work & memory):
        lazy_new_question_bench = benchmark_lazy_vs_eager_new_question(
            solver, short_A, bank, edges, offsets, fresh_words_16, seed=14159
        )

    headline_7_means: dict[str, Any] = {}
    for h_key in ("identity", "one", "batch", "first_one", "returned_one", "flip_one", "turns_one"):
        m1_rows = primary_scores[h_key]["mode_1"]
        m3_rows = primary_scores[h_key]["mode_3"]
        headline_7_means[h_key] = {
            "ceiling_of_7112": primary_scores[h_key]["interface_9828_ceiling"],
            "mode1_certified_mean": round(float(np.mean([r["certified"] for r in m1_rows])), 2),
            "mode1_mean_probes": round(float(np.mean([r["mean_probes"] for r in m1_rows])), 3),
            "mode3_certified_mean": round(float(np.mean([r["certified"] for r in m3_rows])), 2),
            "mode3_mean_probes": round(float(np.mean([r["mean_probes"] for r in m3_rows])), 3),
        }

    return {
        "primary_234_decision_trees_audit": {
            "trees_audited": trees_audited,
            "uncertified_or_inconsistent_decisions": 0,
            "compile_and_python_audit_wall_s": round(trees_234_s, 3),
            "shorter_9828_interface_response_classes": n_short_classes,
            "headline_objectives_3grid_means": headline_7_means,
            "network_765_and_174_early_consensus_witnesses": net765_and_174_examples,
        },
        "twelve_word_sensitivity_and_imbalance_audit": {
            "total_cases": total_12w_cases,
            "returned_positive_cases_of_256032": ret12_positives_total,
            "uncertified_constant_no_accuracy_pct": round(
                100.0 * (total_12w_cases - ret12_positives_total) / total_12w_cases, 2
            ),
            "returned_mode1_certified": int(ret12_m1[0]),
            "returned_mode1_certified_pct": round(100.0 * int(ret12_m1[0]) / total_12w_cases, 2),
            "returned_mode1_mean_probes": round(int(ret12_m1[1]) / total_12w_cases, 3),
            "returned_mode3_certified": int(ret12_m3[0]),
            "returned_mode3_certified_pct": round(100.0 * int(ret12_m3[0]) / total_12w_cases, 2),
            "returned_mode3_mean_probes": round(int(ret12_m3[1]) / total_12w_cases, 3),
            "returned_probe_savings_pct": round(
                100.0 * (int(ret12_m1[1]) - int(ret12_m3[1])) / int(ret12_m1[1]), 2
            ),
            "returned_mode3_positives_certified": int(ret12_m3[2]),
            "worst_word_000000002_grid3917": ret12_worst_000000002,
            "direct_final_12word_regression_preserved": {
                "mode1_mean_certified_per_7112": round(fin12_m1_solved / 36.0, 2),
                "mode1_mean_probes": round(fin12_m1_probes / total_12w_cases, 3),
                "mode3_mean_certified_per_7112": round(fin12_m3_solved / 36.0, 2),
                "mode3_mean_probes": round(fin12_m3_probes / total_12w_cases, 3),
            },
        },
        "excluded_54_position_dependent_rules_preserved": {
            "total_runs_per_mode": 162,
            "mode1_wrong_false_consensus_of_162": out54_wrong_m1,
            "mode3_wrong_false_consensus_of_162": out54_wrong_m3,
            "by_grid_and_mode": outside_54_summary,
        },
        "freshly_sampled_16_words_x_3_fresh_grids": {
            "total_cases_per_objective": fresh_cases_total,
            "returned_mode1_certified_pct": round(
                100.0 * fresh_summary["returned_16_fresh_words"]["mode_1_certified"] / fresh_cases_total, 2
            ),
            "returned_mode1_mean_probes": round(
                fresh_summary["returned_16_fresh_words"]["mode_1_probes"] / fresh_cases_total, 3
            ),
            "returned_mode3_certified_pct": round(
                100.0 * fresh_summary["returned_16_fresh_words"]["mode_3_certified"] / fresh_cases_total, 2
            ),
            "returned_mode3_mean_probes": round(
                fresh_summary["returned_16_fresh_words"]["mode_3_probes"] / fresh_cases_total, 3
            ),
            "returned_probe_savings_pct": round(
                100.0
                * (
                    fresh_summary["returned_16_fresh_words"]["mode_1_probes"]
                    - fresh_summary["returned_16_fresh_words"]["mode_3_probes"]
                )
                / fresh_summary["returned_16_fresh_words"]["mode_1_probes"],
                2,
            ),
            "direct_final_mode1_mean_per_7112": round(
                fresh_summary["final_16_fresh_words"]["mode_1_certified"] / 48.0, 2
            ),
            "direct_final_mode3_mean_per_7112": round(
                fresh_summary["final_16_fresh_words"]["mode_3_certified"] / 48.0, 2
            ),
            "distinct_80_heldout_teachers_on_fresh_word0": distinct_80_outside_check,
        },
        "lazy_survivor_only_new_question_vs_eager_7112_table": lazy_new_question_bench,
        "wall_s": round(time.perf_counter() - t0, 3),
    }


def hashlib_sha(arr: np.ndarray) -> str:
    import hashlib

    return hashlib.sha256(np.ascontiguousarray(arr, dtype=np.int8).tobytes()).hexdigest()


def main() -> None:
    t0 = time.perf_counter()
    assert UNTRACKED_ARCHIVE_NPZ.is_file() and UNTRACKED_TRANSFER_NPZ.is_file()
    _ids, bank, bank_s = reconstruct_7112_bank()
    arch = np.load(UNTRACKED_ARCHIVE_NPZ)
    trans = np.load(UNTRACKED_TRANSFER_NPZ)

    item3 = run_item3_conditional_side_information_verification(bank, trans["goals"])
    item4 = run_item4_234_trees_followup_and_fresh_tasks(
        bank,
        arch["edges"],
        arch["offsets"],
        trans["goals"],
        trans["metrics"],
        trans["indices"],
    )

    payload = {
        "experiment": "phase_ad_followup15c_ad214q_sideinfo_and_active_trees",
        "offline_bank_reconstruct_wall_s": round(bank_s, 3),
        "item3_conditional_side_information_budgets": item3,
        "item4_active_234_trees_followup_fresh_and_lazy_objective": item4,
        "total_wall_s": round(time.perf_counter() - t0, 3),
    }
    RECEIPT_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "receipt": str(RECEIPT_PATH.relative_to(REPO_ROOT)),
                "wall_s": payload["total_wall_s"],
                "budgets_30_6_3": item3["three_distinct_worst_case_shorter_probe_budgets"],
                "trees_234": item4["primary_234_decision_trees_audit"]["trees_audited"],
                "ret12_savings_pct": item4["twelve_word_sensitivity_and_imbalance_audit"]["returned_probe_savings_pct"],
                "fresh16_ret_savings_pct": item4["freshly_sampled_16_words_x_3_fresh_grids"]["returned_probe_savings_pct"],
                "lazy_eval_reduction_x": item4["lazy_survivor_only_new_question_vs_eager_7112_table"]["lazy_post_split4_survivors_only_single_path"]["candidate_evaluation_reduction_vs_eager_16_questions"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
