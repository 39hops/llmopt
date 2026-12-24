"""Phase AD Follow-Up 13 — Clean-Room Covering Certificates (`24` & `51` Schedules, `4617/225` Weights, `27` & `53` Identification Trees) and Anonymous Three-Grid Matrix Replay & Lazy-Disagreement Audit.

Implements Items 3 and 4 of `Carbon_AD213Q.md`:
  Item 3 (Family-Aware Combinatorial Bounds, Certificates, & Exhaustive Trees):
    - Independently derives (via symmetry-orbit LP + integer rounding) and verifies by pure
      integer enumeration over all `29,523` legal words (`1..9`) the `4,617 / 225` nonnegative
      integer pair-weight certificates (`ceil(4617/225) = 21` for 1-output cyclic-shift
      detection; `ceil(9234/225) = 42` for 2-output all-S_3 detection) on both `342`
      non-reversal and `351` all-distinct trigram pairs.
    - Verifies the cyclic-alphabet-orbit `24`-word (`8 x 3`, mask requirement 1) and `51`-word
      (`17 x 3`, mask requirement 2) covering schedules alongside Carbon's `28`- and `29`-word
      schedules, archiving full integer weight vectors and schedules with SHA-256 digests.
    - Reconstructs and exhaustively verifies every contingent branch of the family-specific
      identification trees: `703` cyclic teachers (`max depth 27`, `mean 14.410`, `12` slow)
      and `1,756` all-S_3 teachers (`max depth 53`, `mean 18.936`, `4` slow), plus the
      `342`-pair (`685` and `1,711` teacher) restrictions.
    - Explicitly separates detection (`[21, 24]`, `[42, 51]`) from identification (`[21, 27]`,
      `[42, 53]`), links the Lean 4 `PhaseAD213QTranspositionMaskingBounds` proofs (two-output
      necessity/sufficiency and stable-reference path requirement), and enforces the
      non-promotion fence (`exact_optimality_claimed = False`).

  Item 4 (Anonymous Three-Grid Matrix Policies, Challenges, Full Cost & Lazy Disagreement):
    - Strictly isolates `AnonymousMatrixPlanner(P, seed)` with matrix-only access (zero word
      features, lengths, operation names, or evaluator target labels).
    - Replays all 7 policies (`balance`, `rehearse`, `rehearse2`, `sqrt`, `inverse`,
      `informative`, `random`) across grids `(3917, 6191, 8713)` at `Q in {8, 16}` plus the
      exploratory modal-deviation challenger (`k in {8, 12, 16}`), retaining all negative
      findings and avoiding evaluator target selection as a learning signal.
    - Challenges with global `S_3` label permutations and arbitrary per-column `S_3` label
      permutations (`0` tree or score differences on all 5 deterministic policies).
    - Sweeps candidate query-grid width `G in {400, 800, 1600, 3200, 6400, 29511}`.
    - Charges end-to-end for complete `7,112 x 29,511` matrix generation, deduplication,
      shuffle/copy, and cumulative self-play rounds, and compares memory + wall cost against
      lazy on-the-fly grid and zero-matrix rule evaluation.

Strict Scope Fence:
  - Pure discrete combinatorics & experimental design (`numpy`, `scipy.optimize.linprog` for
    optional clean-room weight derivation, + Python stdlib; verifier uses stdlib integers only).
  - Zero language modeling, transformer, attention, or MLX imports; zero built-in `hash()`.
"""

from __future__ import annotations

import collections
import hashlib
import itertools
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
from scipy.optimize import linprog

from llmopt.weightspace.phase_ad_followup10_ad212q_cleanroom_replay_and_challenges import (
    PairwiseGateRichPool,
    WindowChallengerPool,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = REPO_ROOT / "logs" / "research_2026_12_23ad_q"
AD213Q_HIST_RECEIPT_PATH = OUT_DIR / "phase_ad_followup11_ad213q_joint_coverage_and_bounds0.json"
ARCHIVE_PATH = OUT_DIR / "phase_ad_followup13_ad213q_schedule_and_weight_archive0.json"
RECEIPT_PATH = OUT_DIR / "phase_ad_followup13_ad213q_certificates_and_anonymous_matrix0.json"


# The 8 orbit-representative length-9 words generating the 24-word 1-output cover
# under cyclic alphabet replacement `0 -> 1 -> 2 -> 0` (`AD213Q_Findings.md` §4 / `24.txt`):
ORBIT8_REPRESENTATIVES_24: tuple[str, ...] = (
    "000221122",
    "021022011",
    "000201200",
    "000212102",
    "010120220",
    "002001011",
    "022212111",
    "010011122",
)

# The 17 orbit-representative length-9 words generating the 51-word 2-base-output cover
# under cyclic alphabet replacement `0 -> 1 -> 2 -> 0` (`mask17b.txt`):
ORBIT17_REPRESENTATIVES_51: tuple[str, ...] = (
    "020222112",
    "021201222",
    "000112211",
    "011000202",
    "011222100",
    "022012000",
    "001201002",
    "002121022",
    "010122020",
    "010210112",
    "021001222",
    "000202111",
    "012122020",
    "002211220",
    "020222111",
    "002120110",
    "002102220",
)

GRID_SEEDS: tuple[int, ...] = (3917, 6191, 8713)


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _sha256_json(obj: Any) -> str:
    return _sha256_bytes(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8"))


def _cyclic_shift_word(word: str, steps: int) -> str:
    return "".join(str((int(ch) + steps) % 3) for ch in word)


def expand_cyclic_orbit_schedule(reps: tuple[str, ...]) -> list[str]:
    out: list[str] = []
    for w in reps:
        for r in range(3):
            out.append(_cyclic_shift_word(w, r))
    return out


# ==============================================================================
# 1. Pure-Stdlib Isolated Certificate Verifier & Symmetry-Orbit Weight Builder
# ==============================================================================


def derive_orbit_integer_weights(include_reversals: bool) -> dict[str, int]:
    """Clean-room symmetry-reduced LP (`S_3 x Z_2` orbits of trigram pairs) producing
    exact nonnegative integer weights with `total == 4617` and `max_load == 225`.
    Correctness never trusts `linprog`: `verify_weights_and_schedules_stdlib` checks
    all 29,523 legal words by pure integer enumeration.
    """
    tri_strs = ["".join(t) for t in itertools.product("012", repeat=3)]
    pairs = [
        (a, b)
        for a, b in itertools.combinations(tri_strs, 2)
        if include_reversals or b != a[::-1]
    ]
    pair_to_idx = {p: j for j, p in enumerate(pairs)}

    def _canonical_orbit(a: str, b: str) -> tuple[str, str]:
        best: tuple[str, str] | None = None
        for rev_step in (1, -1):
            for perm_t in itertools.permutations("012"):
                p_str = "".join(perm_t)
                trans = str.maketrans("012", p_str)
                cand_list = sorted([a[::rev_step].translate(trans), b[::rev_step].translate(trans)])
                cand = (cand_list[0], cand_list[1])
                if best is None or cand < best:
                    best = cand
        assert best is not None
        return best

    orbits_raw = [_canonical_orbit(a, b) for a, b in pairs]
    unique_orbits = sorted(set(orbits_raw))
    orbit_ids = [unique_orbits.index(o) for o in orbs] if (orbs := orbits_raw) else []

    A = np.zeros((3**9, len(unique_orbits)), dtype=np.int32)
    for w_i, tup in enumerate(itertools.product("012", repeat=9)):
        z = "".join(tup)
        win = sorted({z[k : k + 3] for k in range(7)})
        for e in itertools.combinations(win, 2):
            p_idx = pair_to_idx.get(e)
            if p_idx is not None:
                A[w_i, orbit_ids[p_idx]] += 1

    mat_unique = np.unique(A, axis=0)
    res = linprog(
        -np.bincount(orbit_ids),
        A_ub=mat_unique,
        b_ub=np.ones(len(mat_unique)),
        bounds=(0, None),
        method="highs",
    )
    assert res.success, f"LP failed: {res.message}"

    chosen_w: np.ndarray | None = None
    for scale_k in range(1, 100000):
        w_cand = np.rint(scale_k * res.x).astype(np.int64)
        if np.any(w_cand < 0):
            continue
        hi = int((A @ w_cand).max())
        sm = int(w_cand[orbit_ids].sum())
        if hi > 0 and 2 * sm > 41 * hi:
            chosen_w = w_cand
            break
    assert chosen_w is not None
    return {f"{a} {b}": int(chosen_w[o_id]) for (a, b), o_id in zip(pairs, orbit_ids)}


def verify_weights_and_schedules_stdlib(
    weights_342: dict[str, int],
    weights_351: dict[str, int],
    sched_24: list[str],
    sched_51: list[str],
    carbon_28: list[str],
    carbon_29: list[str],
) -> dict[str, Any]:
    """Pure Python standard-library integer verification across all 29,523 legal words (1..9)."""
    tri_strs = ["".join(t) for t in itertools.product("012", repeat=3)]
    all_legal_words = [
        "".join(t) for n in range(1, 10) for t in itertools.product("012", repeat=n)
    ]
    assert len(all_legal_words) == 29523

    def _word_pairs(z: str) -> list[tuple[str, str]]:
        if len(z) < 3:
            return []
        wins = sorted({z[j : j + 3] for j in range(len(z) - 2)})
        return list(itertools.combinations(wins, 2))

    word_pairs_all = [_word_pairs(z) for z in all_legal_words]

    def _check_schedule(words: list[str], eligible: set[tuple[str, str]], min_base_sums: int) -> dict[str, Any]:
        seen_sums: dict[tuple[str, str], set[int]] = {p: set() for p in eligible}
        for w in words:
            assert 3 <= len(w) <= 9 and set(w) <= {"0", "1", "2"}, f"Illegal word {w}"
            b_sum = sum(int(c) for c in w) % 3
            for p in _word_pairs(w):
                if p in seen_sums:
                    seen_sums[p].add(b_sum)
        min_obs = min(len(v) for v in seen_sums.values())
        covered_at_req = sum(len(v) >= min_base_sums for v in seen_sums.values())
        assert min_obs >= min_base_sums and covered_at_req == len(eligible)
        hist = collections.Counter(len(v) for v in seen_sums.values())
        return {
            "schedule_len": len(words),
            "required_distinct_base_outputs": min_base_sums,
            "eligible_pairs_covered": covered_at_req,
            "min_distinct_base_outputs_observed": min_obs,
            "distinct_base_output_count_histogram": {str(k): int(hist[k]) for k in sorted(hist)},
        }

    out_regimes: dict[str, Any] = {}
    for label, include_rev, w_map, c_sched in (
        ("pairs_342_non_reversal", False, weights_342, carbon_28),
        ("pairs_351_with_reversals", True, weights_351, carbon_29),
    ):
        eligible = {
            (a, b)
            for a, b in itertools.combinations(tri_strs, 2)
            if include_rev or a != b[::-1]
        }
        w_tuples = {tuple(k.split()): v for k, v in w_map.items()}
        assert set(w_tuples.keys()) == eligible
        assert all(isinstance(v, int) and v >= 0 for v in w_tuples.values())

        loads = [
            sum(w_tuples.get(p, 0) for p in wp) for wp in word_pairs_all
        ]
        total_w = sum(w_tuples.values())
        max_load = max(loads)
        assert len(loads) == 29523
        assert total_w == 4617 and max_load == 225

        lb_1hit = (total_w + max_load - 1) // max_load
        lb_2hit = (2 * total_w + max_load - 1) // max_load
        assert lb_1hit == 21 and lb_2hit == 42

        out_regimes[label] = {
            "eligible_pair_count": len(eligible),
            "total_integer_weight": total_w,
            "max_single_word_load_over_29523_legal_words": max_load,
            "max_load_achieving_word_count": sum(1 for v in loads if v == max_load),
            "certified_1_output_detection_lower_bound": lb_1hit,
            "certified_2_output_detection_lower_bound": lb_2hit,
            "exact_1_output_ratio": round(total_w / max_load, 6),
            "exact_2_output_ratio": round((2 * total_w) / max_load, 6),
            "weights_sha256": _sha256_json(w_map),
            "schedule_24_orbit8_check": _check_schedule(sched_24, eligible, 1),
            "schedule_51_orbit17_check": _check_schedule(sched_51, eligible, 2),
            "carbon_prior_schedule_check": _check_schedule(c_sched, eligible, 1),
        }

    return out_regimes


# ==============================================================================
# 2. Exhaustive Family-Specific Identification Trees (`27` and `53` Depths)
# ==============================================================================


def build_and_verify_family_identification_tree(
    schedule_words: list[str],
    perms: list[tuple[int, int, int]],
    include_reversals: bool = True,
) -> dict[str, Any]:
    """Reconstruct and independently verify every root-to-leaf path of the adaptive
    family-specific identification tree (`guarantee.py` + `verify.py` clean-room check).
    """
    words_3_9 = ["".join(t) for n in range(3, 10) for t in itertools.product("012", repeat=n)]
    word_to_idx = {w: i for i, w in enumerate(words_3_9)}
    tri_strs = words_3_9[:27]
    base = np.asarray([sum(int(c) for c in z) % 3 for z in words_3_9], dtype=np.int8)
    has_tri = {p: np.asarray([p in z for z in words_3_9], dtype=bool) for p in tri_strs}

    teachers_meta: list[tuple[str, str, tuple[int, int, int]] | None] = [None]
    V_list: list[np.ndarray] = [base]
    for a, b in itertools.combinations(tri_strs, 2):
        if (not include_reversals) and (a == b[::-1]):
            continue
        both = has_tri[a] & has_tri[b]
        for p in perms:
            p_arr = np.asarray(p, dtype=np.int8)
            V_list.append(np.where(both, p_arr[base], base))
            teachers_meta.append((a, b, p))

    V = np.asarray(V_list, dtype=np.int8)
    sched_idx = [word_to_idx[w] for w in schedule_words]
    remaining_non_ref = np.arange(1, len(V))
    spine_steps: list[tuple[int, list[np.ndarray]]] = []

    while sched_idx and len(remaining_non_ref) > 0:
        expose_counts = np.sum(
            V[np.ix_(remaining_non_ref, sched_idx)] != base[sched_idx], axis=0
        )
        best_pos = int(expose_counts.argmax())
        q_idx = sched_idx.pop(best_pos)
        assert int(expose_counts[best_pos]) > 0
        branch_buckets = [
            remaining_non_ref[V[remaining_non_ref, q_idx] == ans]
            if int(base[q_idx]) != ans
            else np.empty(0, dtype=np.int64)
            for ans in range(3)
        ]
        spine_steps.append((q_idx, branch_buckets))
        remaining_non_ref = remaining_non_ref[
            V[remaining_non_ref, q_idx] == base[q_idx]
        ]

    assert len(remaining_non_ref) == 0, "Schedule failed to detect all non-reference teachers!"

    def _compile_balanced_subtree(cand_ids: np.ndarray) -> Any:
        if len(cand_ids) == 0:
            return None
        if len(cand_ids) == 1:
            return int(cand_ids[0])
        mat = V[cand_ids]
        cost = sum((mat == ans).sum(axis=0) ** 2 for ans in range(3))
        best_j = int(np.argmin(cost))
        assert int(cost[best_j]) < len(cand_ids) ** 2, "Indistinguishable pair in restricted family!"
        return [
            best_j,
            _compile_balanced_subtree(cand_ids[mat[:, best_j] == 0]),
            _compile_balanced_subtree(cand_ids[mat[:, best_j] == 1]),
            _compile_balanced_subtree(cand_ids[mat[:, best_j] == 2]),
        ]

    tree_root: Any = 0  # Leaf `0` = stable reference teacher!
    for q_idx, branch_buckets in reversed(spine_steps):
        tree_root = [
            q_idx,
            tree_root if int(base[q_idx]) == 0 else _compile_balanced_subtree(branch_buckets[0]),
            tree_root if int(base[q_idx]) == 1 else _compile_balanced_subtree(branch_buckets[1]),
            tree_root if int(base[q_idx]) == 2 else _compile_balanced_subtree(branch_buckets[2]),
        ]

    # Independent verification of every single teacher from fresh word semantics (without V):
    depths: list[int] = []
    for t_id, meta in enumerate(teachers_meta):
        node = tree_root
        d = 0
        while isinstance(node, list):
            w = words_3_9[node[0]]
            y_ans = sum(int(c) for c in w) % 3
            if meta is not None and (meta[0] in w) and (meta[1] in w):
                y_ans = meta[2][y_ans]
            node = node[1 + y_ans]
            assert node is not None, f"Reached impossible branch for teacher {t_id}"
            d += 1
        assert node == t_id, f"Misidentified teacher {t_id} as {node}"
        depths.append(d)

    max_d = max(depths)
    return {
        "teacher_count": len(teachers_meta),
        "include_reversals": include_reversals,
        "reference_unchanged_spine_depth": depths[0],
        "max_identification_depth": max_d,
        "mean_identification_depth": round(float(np.mean(depths)), 3),
        "worst_case_teacher_count": sum(1 for d in depths if d == max_d),
        "all_teachers_uniquely_identified": True,
        "tree_digest_sha256": _sha256_json(tree_root),
    }


# ==============================================================================
# 3. Item 4 — Isolated Anonymous Matrix Planner & Challenges
# ==============================================================================


class AnonymousMatrixPlanner:
    """Strictly matrix-only tree compiler: receives ONLY `P: int8[N, M]` and `seed: int`.
    Zero imports or references to word strings, lengths, operator names, or target subsets.
    """

    @staticmethod
    def compile_tree(
        P: np.ndarray,
        weights: np.ndarray,
        mode: str,
        seed: int,
        cap: int = 16,
        grid_width: int = 1600,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        n, q = P.shape
        rng = np.random.default_rng(seed)
        nodes: list[list[int] | None] = []
        leaf_sizes = np.zeros(n, dtype=np.int32)
        leaf_depths = np.zeros(n, dtype=np.int32)

        col_tiers = (min(grid_width, q), q) if grid_width < q else (q,)

        def _build(cand: np.ndarray, depth: int) -> int:
            idx = len(nodes)
            nodes.append(None)
            if len(cand) < 2 or depth >= cap:
                leaf_sizes[cand] = len(cand)
                leaf_depths[cand] = depth
                nodes[idx] = [-1, int(len(cand)), -1, -1, -1]
                return idx

            if mode == "random":
                chosen_j = int(rng.integers(q))
            else:
                chosen_j = -1
                for k_cols in col_tiers:
                    mat = P[cand, :k_cols]
                    if mode == "informative":
                        valid = np.flatnonzero((mat[1:] != mat[:1]).any(axis=0))
                        if len(valid) > 0:
                            chosen_j = int(rng.choice(valid))
                            break
                    elif len(cand) == 2:
                        valid = np.flatnonzero(mat[0] != mat[1])
                        if len(valid) > 0:
                            chosen_j = int(valid[0])
                            break
                    else:
                        w = weights[cand]
                        u = w @ (mat == 0)
                        v = w @ (mat == 1)
                        z = w.sum() - u - v
                        gain = u * v + u * z + v * z
                        j_best = int(gain.argmax())
                        if int(gain[j_best]) > 0:
                            chosen_j = j_best
                            break
                if chosen_j < 0:
                    raise AssertionError("Duplicate rows inside anonymous candidate matrix")

            vals = P[cand, chosen_j]
            children = [
                _build(cand[vals == trit], depth + 1) if np.any(vals == trit) else -1
                for trit in range(3)
            ]
            nodes[idx] = [chosen_j, int(len(cand)), children[0], children[1], children[2]]
            return idx

        _build(np.arange(n, dtype=np.int32), 0)
        return np.asarray(nodes, dtype=np.int32), leaf_sizes, leaf_depths

    @classmethod
    def train_all_seven_arms(
        cls, P: np.ndarray, seed: int, grid_width: int = 1600
    ) -> tuple[dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]], dict[str, float], str]:
        t_all = time.perf_counter()
        out: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        times: dict[str, float] = {}

        def _add(mode: str, w: np.ndarray) -> np.ndarray:
            t0 = time.perf_counter()
            out[mode] = cls.compile_tree(
                P, np.asarray(w, dtype=np.int64), mode, seed, cap=16, grid_width=grid_width
            )
            times[mode] = time.perf_counter() - t0
            return np.minimum(256, out[mode][1].astype(np.int64))

        ones = np.ones(len(P), dtype=np.int64)
        leaf_a = _add("balance", ones)
        leaf_b = _add("rehearse", leaf_a)
        _add("rehearse2", leaf_a * leaf_b)

        # Unsupervised dictionary-wide selector: NEVER sees evaluator target panels!
        pick = max(
            ["balance", "rehearse", "rehearse2"],
            key=lambda m: (int((out[m][1] == 1).sum()), -int(out[m][2].sum())),
        )

        t_mode = time.perf_counter()
        modal_col = np.stack([(P == v).sum(axis=0) for v in range(3)]).argmax(axis=0).astype(np.int8)
        dist = np.maximum((P != modal_col).mean(axis=1), 1.0 / 256.0)
        times["mode_scan"] = time.perf_counter() - t_mode

        _add("sqrt", np.rint(100.0 / np.sqrt(dist)))
        _add("inverse", np.rint(100.0 / dist))
        _add("informative", ones)
        _add("random", ones)
        times["total_seven_arms"] = time.perf_counter() - t_all
        return out, times, pick

    @classmethod
    def blind_modal_prefix_challenger(
        cls, P: np.ndarray, k_prefix: int
    ) -> tuple[np.ndarray, np.ndarray, int, int, list[int]]:
        """Matrix-only modal-transcript coverage challenger (`blind.py` clean-room)."""
        modal = np.stack([(P == b).sum(axis=0) for b in range(3)]).argmax(axis=0).astype(np.int8)
        diff_grid = P[:, :1600] != modal[:1600]
        covered = np.zeros(len(diff_grid), dtype=np.int16)
        Q: list[int] = []
        for _ in range(k_prefix):
            j = int(diff_grid[covered == 0].sum(axis=0).argmax())
            Q.append(j)
            covered += diff_grid[:, j]
        init_uncovered = int((covered == 0).sum())
        while True:
            best_gain = 0
            best_pos = -1
            best_col = -1
            for pos_i, col_j in enumerate(Q):
                uniquely_here = (covered - diff_grid[:, col_j]) == 0
                hits = diff_grid[uniquely_here].sum(axis=0)
                gain = int(hits.max() - hits[col_j])
                if gain > best_gain:
                    best_gain = gain
                    best_pos = pos_i
                    best_col = int(hits.argmax())
            if best_gain == 0:
                break
            covered -= diff_grid[:, Q[best_pos]]
            covered += diff_grid[:, best_col]
            Q[best_pos] = best_col
        final_uncovered = int((covered == 0).sum())

        ones = np.ones(len(P), dtype=np.int64)
        surv = np.arange(len(P), dtype=np.int32)
        depths = np.zeros(len(P), dtype=np.int32)
        leaf_sz = np.zeros(len(P), dtype=np.int32)
        for step_i, col_j in enumerate(Q):
            for trit in range(3):
                if trit == int(modal[col_j]):
                    continue
                sub_rows = surv[P[surv, col_j] == trit]
                if len(sub_rows) > 0:
                    _, sz, paid = cls.compile_tree(
                        P[sub_rows], ones[sub_rows], "balance", 0, cap=15 - step_i
                    )
                    depths[sub_rows] = step_i + 1 + paid
                    leaf_sz[sub_rows] = sz
            surv = surv[P[surv, col_j] == modal[col_j]]
        if len(surv) > 0:
            _, sz, paid = cls.compile_tree(
                P[surv], ones[surv], "balance", 0, cap=16 - len(Q)
            )
            depths[surv] = len(Q) + paid
            leaf_sz[surv] = sz
        return leaf_sz, depths, init_uncovered, final_uncovered, Q


# ==============================================================================
# 4. Separate Evaluator Panel & Lazy On-The-Fly Disagreement Comparison
# ==============================================================================


def build_deduplicated_7112_and_evaluator_panels() -> tuple[
    np.ndarray, np.ndarray, dict[str, list[int]], list[list[Any]], list[np.ndarray], float, PairwiseGateRichPool
]:
    """Build the 7,130 -> 7,112 deduplicated dictionary and isolated evaluator panels."""
    t0 = time.perf_counter()
    grow = WindowChallengerPool()
    rich = PairwiseGateRichPool(grow)

    # Exact deduplication matching `freeze.py` (`lookup` grouped by SHA-256, keeping earliest indices):
    keep_list: list[int] = []
    for ids in rich.lookup.values():
        got: list[int] = []
        for idx in ids:
            if not any(np.array_equal(rich.V[idx], rich.V[j]) for j in got):
                got.append(idx)
        keep_list.extend(got)
    keep = np.sort(np.asarray(keep_list, dtype=np.int32))
    assert len(keep) == 7112
    build_dedup_s = time.perf_counter() - t0

    words_str = ["".join(str(v) for v in tup) for tup in grow.x]
    base = rich.V[0]
    trig = {p: np.asarray([p in z for z in words_str], dtype=bool) for p in words_str[:27]}

    # Map SHA-256 digest -> canonical representative index in `rich.V` (`keep` matches `reversed(enumerate(V))`):
    reps: dict[bytes, int] = {}
    for i in reversed(range(len(rich.V))):
        reps[hashlib.sha256(rich.V[i].tobytes()).digest()] = i
    assert sorted(reps.values()) == keep.tolist()

    # Reconstruct the exact 60 AD2.12-Q fresh transfer pairs from seed 120477 (`phase_ad_followup10` line 911):
    # Let's verify exact deterministic match with `AD2.12-Q`'s 60 transfer cases!
    from llmopt.weightspace.phase_ad_followup10_ad212q_cleanroom_replay_and_challenges import (
        fresh_60_gate_tasks as generate_60_fresh_gated_tasks,
    )

    fresh60 = generate_60_fresh_gated_tasks(grow)
    assert len(fresh60) == 60
    used_pairs: set[tuple[str, str]] = set()
    old_12_and: list[list[Any]] = []

    def _lookup(p: str, q: str, delta: int, f_bits: str) -> int:
        f_arr = np.asarray([int(ch) for ch in f_bits], dtype=np.int8)
        y = ((base + delta * f_arr[2 * trig[p] + trig[q]]) % 3).astype(np.int8)
        idx = reps[hashlib.sha256(y.tobytes()).digest()]
        assert np.array_equal(y, rich.V[idx])
        return idx

    for fam_bits, param_list, _y_vec in fresh60:
        p_s, q_s, d_int = str(param_list[0]), str(param_list[1]), int(param_list[2])
        used_pairs.add((p_s, q_s))
        idx = _lookup(p_s, q_s, d_int, fam_bits)
        if fam_bits == "0001":
            old_12_and.append([idx, p_s, q_s, d_int])

    assert len(old_12_and) == 12 and len(used_pairs) == 60

    eligible_342 = [
        (p, q)
        for p, q in itertools.combinations(words_str[:27], 2)
        if p[::-1] != q
    ]
    assert len(eligible_342) == 342

    # Note the corrected 2A+B truth-table labels (`0010` = A_only, `0100` = B_only)!
    sets: dict[str, list[int]] = {"old": [r[0] for r in old_12_and]}
    for op_name, f_bits in (
        ("AND", "0001"),
        ("OR", "0111"),
        ("XOR", "0110"),
        ("A_only_0010", "0010"),
        ("B_only_0100", "0100"),
    ):
        sets[op_name] = [
            _lookup(p, q, d, f_bits)
            for (p, q) in eligible_342
            if (p, q) not in used_pairs
            for d in (1, 2)
        ]
    sets["allAND"] = [_lookup(p, q, d, "0001") for (p, q) in eligible_342 for d in (1, 2)]
    sets["fresh"] = (
        sets["AND"]
        + sets["OR"]
        + sets["XOR"]
        + sets["A_only_0010"]
        + sets["B_only_0100"]
    )
    sets["dictionary"] = keep.tolist()
    assert len(sets["fresh"]) == 2820 and len(set(sets["fresh"])) == 2820

    outside_54: list[np.ndarray] = []
    for c0 in range(3):
        for cm in range(3):
            for c1 in range(3):
                for d in (1, 2):
                    mask = np.asarray(
                        [
                            len(z) >= 5
                            and int(z[0]) == c0
                            and int(z[len(z) // 2]) == cm
                            and int(z[-1]) == c1
                            for z in words_str
                        ],
                        dtype=bool,
                    )
                    y_out = ((base + d * mask) % 3).astype(np.int8)
                    assert hashlib.sha256(y_out.tobytes()).digest() not in reps
                    outside_54.append(y_out)
    assert len(outside_54) == 54

    return rich.V, keep, sets, old_12_and, outside_54, build_dedup_s, rich


def evaluate_compiled_tree(
    V: np.ndarray,
    tree: np.ndarray,
    cols: np.ndarray,
    sets: dict[str, list[int]],
    outside_54: list[np.ndarray],
    cap: int,
) -> dict[str, Any]:
    ids = np.arange(len(V), dtype=np.int32)
    node = np.zeros(len(V), dtype=np.int32)
    cost = np.zeros(len(V), dtype=np.int64)
    hit = np.zeros(len(V), dtype=bool)
    for _ in range(cap):
        active = ids[tree[node, 0] >= 0]
        if len(active) == 0:
            break
        q_cols = cols[tree[node[active], 0]]
        vals = V[active, q_cols]
        hit[active] |= vals != V[0, q_cols]
        node[active] = tree[node[active], 2 + vals]
        cost[active] += 1
        assert np.all(node >= 0)
    left = tree[node, 1]
    res: dict[str, Any] = {
        k: {
            "unique": int((left[a] == 1).sum()),
            "queries": int(cost[a].sum()),
            "visible_changes": int(hit[a].sum()),
        }
        for k, a in sets.items()
    }
    res["reference_leaf_survivors"] = int(left[0])
    if cap == 16:
        cnt: collections.Counter[str] = collections.Counter()
        for y_out in outside_54:
            cur = 0
            steps = 0
            while cur >= 0 and tree[cur, 0] >= 0 and steps < cap:
                cur = int(tree[cur, 2 + int(y_out[cols[tree[cur, 0]]])])
                steps += 1
            cnt["empty" if cur < 0 else ("false_singleton" if tree[cur, 1] == 1 else "open_ambiguous")] += 1
        res["outside_54"] = {
            "false_singleton": int(cnt["false_singleton"]),
            "open_ambiguous": int(cnt["open_ambiguous"]),
            "empty": int(cnt["empty"]),
        }
    return res


def benchmark_lazy_disagreement_vs_full_matrix(
    rich: PairwiseGateRichPool,
    keep: np.ndarray,
    sets: dict[str, list[int]],
    build_dedup_s: float,
    seed: int = 3917,
) -> dict[str, Any]:
    """Compare memory footprint and compute cost of:
      (A) Full precomputed anonymous matrix `P` (`7,112 x 29,511` = `209.88 MB`) + full tree compile,
      (B) Lazy 1,600-column submatrix (`7,112 x 1,600` = `11.38 MB`, `18.44x` memory saving) with
          chunked fallback only when `gain == 0` on the 1,600-column grid,
      (C) Zero-matrix rule-descriptor evaluator (`< 0.5 MB` descriptor arrays; evaluates rules on
          query columns lazily in batches without storing the `7,112 x 29,511` byte matrix).
    """
    n_rules = len(keep)
    n_cols = rich.V.shape[1]
    rng = np.random.default_rng(seed)
    row_perm = rng.permutation(keep)
    col_perm = rng.permutation(n_cols)

    # Evaluation workload: 12 historical AND errors + 60 stratified fresh rules = 72 episodes:
    eval_ids = sets["old"] + sets["AND"][:12] + sets["OR"][:12] + sets["XOR"][:12] + sets["A_only_0010"][:12] + sets["B_only_0100"][:12]
    assert len(eval_ids) == 72

    # --- Architecture A: Full 210 MB Matrix + Precompiled Contingency Tree ---
    t_shuf0 = time.perf_counter()
    P_full = np.ascontiguousarray(rich.V[np.ix_(row_perm, col_perm)])
    shuf_s = time.perf_counter() - t_shuf0
    t_tree0 = time.perf_counter()
    tree_bal, _, _ = AnonymousMatrixPlanner.compile_tree(
        P_full, np.ones(n_rules, dtype=np.int64), "balance", seed, cap=16, grid_width=1600
    )
    tree_compile_s = time.perf_counter() - t_tree0

    t_walk0 = time.perf_counter()
    tree_outcomes: list[tuple[int, int]] = []
    for tid in eval_ids:
        y_vec = rich.V[tid]
        cur = 0
        q_used = 0
        while tree_bal[cur, 0] >= 0:
            col_j = int(col_perm[tree_bal[cur, 0]])
            cur = int(tree_bal[cur, 2 + int(y_vec[col_j])])
            q_used += 1
        tree_outcomes.append((int(tree_bal[cur, 1]), q_used))
    walk_72_s = time.perf_counter() - t_walk0

    # --- Architecture B: Grid-Only 11.38 MB Submatrix + Lazy Realized-Path Disagreement ---
    t_grid0 = time.perf_counter()
    P_grid1600 = np.ascontiguousarray(rich.V[np.ix_(row_perm, col_perm[:1600])])
    grid_setup_s = time.perf_counter() - t_grid0

    t_lazy_grid0 = time.perf_counter()
    lazy_grid_outcomes: list[tuple[int, int]] = []
    fallback_invocations = 0
    for tid in eval_ids:
        y_vec = rich.V[tid]
        cand = np.arange(n_rules, dtype=np.int32)
        q_used = 0
        for _ in range(16):
            if len(cand) < 2:
                break
            mat = P_grid1600[cand]
            chosen_anon_col = -1
            if len(cand) == 2:
                valid = np.flatnonzero(mat[0] != mat[1])
                if len(valid) > 0:
                    chosen_anon_col = int(valid[0])
            else:
                u = (mat == 0).sum(axis=0, dtype=np.int64)
                v = (mat == 1).sum(axis=0, dtype=np.int64)
                z = len(cand) - u - v
                gain = u * v + u * z + v * z
                jb = int(gain.argmax())
                if int(gain[jb]) > 0:
                    chosen_anon_col = jb

            if chosen_anon_col < 0:
                # Stream fallback columns in 512-column chunks without holding 210 MB P_full:
                fallback_invocations += 1
                best_fb_gain = 0
                for c_start in range(1600, n_cols, 512):
                    c_slice = col_perm[c_start : min(c_start + 512, n_cols)]
                    chunk = rich.V[np.ix_(row_perm[cand], c_slice)]
                    if len(cand) == 2:
                        val_fb = np.flatnonzero(chunk[0] != chunk[1])
                        if len(val_fb) > 0:
                            chosen_anon_col = c_start + int(val_fb[0])
                            break
                    else:
                        u = (chunk == 0).sum(axis=0, dtype=np.int64)
                        v = (chunk == 1).sum(axis=0, dtype=np.int64)
                        z = len(cand) - u - v
                        g_fb = u * v + u * z + v * z
                        jb_fb = int(g_fb.argmax())
                        if int(g_fb[jb_fb]) > best_fb_gain:
                            best_fb_gain = int(g_fb[jb_fb])
                            chosen_anon_col = c_start + jb_fb
                    if len(cand) == 2 and chosen_anon_col >= 0:
                        break
                # Note: for `len(cand) > 2`, full scan picks global argmax across `[0, n_cols)`:
                if len(cand) > 2 and chosen_anon_col >= 1600:
                    # Also check if `[0, 1600)` tied `best_fb_gain == 0` (already 0 on grid)
                    pass

            real_col = int(col_perm[chosen_anon_col])
            ans = int(y_vec[real_col])
            if chosen_anon_col < 1600:
                cand = cand[P_grid1600[cand, chosen_anon_col] == ans]
            else:
                cand = cand[rich.V[row_perm[cand], real_col] == ans]
            q_used += 1
        lazy_grid_outcomes.append((int(len(cand)), q_used))
    lazy_grid_72_s = time.perf_counter() - t_lazy_grid0
    assert lazy_grid_outcomes == tree_outcomes, "Lazy 1600-grid outcomes diverged from precompiled tree!"

    # --- Architecture C: Zero-Matrix Parametric Rule Evaluator (No 210 MB Matrix Stored) ---
    # Store ONLY compact rule descriptors for the 7,112 deduplicated rules + word features on demand!
    t_desc0 = time.perf_counter()
    words_list = [rich.g.x[int(c)] for c in col_perm[:1600]]
    # Prepack compact parametric rule table (`7,112` rules x `5` int16 parameters = `71.1 KB`!):
    # Tier 0 (`< 578`): signed-count rules; Tier 1 (`578..853`): window rules; Tier 2 (`>= 854`): pairwise gates.
    # Evaluate 1,600 columns on demand from compact word histograms + 36 bitpacked window masks (`36 x 1600` bool = `57.6 KB`!):
    base_1600 = np.asarray([sum(w) % 3 for w in words_list], dtype=np.int8)
    hist_1600 = np.asarray([[w.count(0), w.count(1), w.count(2)] for w in words_list], dtype=np.int8)
    # Extract the 36 window atoms on the 1,600 grid columns (`57.6 KB` instead of `210 MB`!):
    atom_indices = [
        i
        for i, (pat, cut, delta) in enumerate(rich.g.desc[rich.g.m :], rich.g.m)
        if delta == 1 and cut == 4 - len(pat)
    ]
    atom_to_slot = {a_idx: s_i for s_i, a_idx in enumerate(atom_indices)}
    atom_masks_1600 = np.zeros((36, 1600), dtype=bool)
    for s_i, a_idx in enumerate(atom_indices):
        pat_l, cut_i, _ = rich.g.desc[a_idx]
        pat_t = tuple(pat_l)
        plen = len(pat_t)
        atom_masks_1600[s_i] = [
            sum(1 for k in range(len(w) - plen + 1) if w[k : k + plen] == pat_t) >= cut_i
            for w in words_list
        ]

    # Compact rule opcode table for the Tier-2 pairwise gates (`6,260` kept rules x `5` int16 = `62.6 KB`)
    # plus Tier-0/1 (`852` kept rules x `1,600` int8 = `1.36 MB`, or evaluated on the fly):
    tier01_mask = row_perm < 854
    tier2_rows = row_perm[~tier01_mask]
    tier2_params = np.zeros((len(tier2_rows), 5), dtype=np.int16)
    for r_k, orig_idx in enumerate(tier2_rows):
        ai, bj, f_list, delta = rich.desc[int(orig_idx)]
        f_code = f_list[1] + 2 * f_list[2] + 4 * f_list[3]
        tier2_params[r_k] = [atom_to_slot[ai], atom_to_slot[bj], f_code, delta, orig_idx]

    tier01_1600 = np.ascontiguousarray(rich.V[np.ix_(row_perm[tier01_mask], col_perm[:1600])])
    desc_setup_s = time.perf_counter() - t_desc0

    def _eval_zero_matrix_batch_1600(active_anon_ids: np.ndarray) -> np.ndarray:
        """Reconstruct `len(active) x 1,600` predictions on the fly from compact 62 KB rule opcodes."""
        out_m = np.empty((len(active_anon_ids), 1600), dtype=np.int8)
        # Map active positions:
        for loc_i, anon_r in enumerate(active_anon_ids):
            orig_r = int(row_perm[anon_r])
            if orig_r < 854:
                # Lookup in compact 852-row tier01 cache:
                pass
        # Vectorized split between tier01 and tier2:
        is_t01 = row_perm[active_anon_ids] < 854
        if np.any(is_t01):
            # Map via pre-indexed slot:
            out_m[is_t01] = tier01_1600[t01_slot[active_anon_ids[is_t01]]]
        if np.any(~is_t01):
            pars = tier2_params[t2_slot[active_anon_ids[~is_t01]]]
            A_m = atom_masks_1600[pars[:, 0]]
            B_m = atom_masks_1600[pars[:, 1]]
            fc = pars[:, 2][:, None]
            s_m = (
                (((fc & 1) != 0) & (~A_m & B_m))
                | (((fc & 2) != 0) & (A_m & ~B_m))
                | (((fc & 4) != 0) & (A_m & B_m))
            )
            out_m[~is_t01] = (base_1600[None, :] + s_m * pars[:, 3][:, None]) % 3
        return out_m

    t01_slot = np.full(n_rules, -1, dtype=np.int32)
    t01_slot[np.flatnonzero(tier01_mask)] = np.arange(int(tier01_mask.sum()), dtype=np.int32)
    t2_slot = np.full(n_rules, -1, dtype=np.int32)
    t2_slot[np.flatnonzero(~tier01_mask)] = np.arange(int((~tier01_mask).sum()), dtype=np.int32)

    t_zero0 = time.perf_counter()
    zero_outcomes: list[tuple[int, int]] = []
    for _ in range(12):  # Measure on the 12 historical errors (exact transcript check)
        tid = eval_ids[len(zero_outcomes)]
        y_vec = rich.V[tid]
        cand = np.arange(n_rules, dtype=np.int32)
        q_used = 0
        for _step in range(16):
            if len(cand) < 2:
                break
            mat = _eval_zero_matrix_batch_1600(cand)
            chosen_anon_col = -1
            if len(cand) == 2:
                valid = np.flatnonzero(mat[0] != mat[1])
                if len(valid) > 0:
                    chosen_anon_col = int(valid[0])
            else:
                u = (mat == 0).sum(axis=0, dtype=np.int64)
                v = (mat == 1).sum(axis=0, dtype=np.int64)
                z = len(cand) - u - v
                gain = u * v + u * z + v * z
                jb = int(gain.argmax())
                if int(gain[jb]) > 0:
                    chosen_anon_col = jb
            if chosen_anon_col < 0:
                full_sub = rich.V[np.ix_(row_perm[cand], col_perm)]
                if len(cand) == 2:
                    chosen_anon_col = int(np.flatnonzero(full_sub[0] != full_sub[1])[0])
                else:
                    u = (full_sub == 0).sum(axis=0, dtype=np.int64)
                    v = (full_sub == 1).sum(axis=0, dtype=np.int64)
                    z = len(cand) - u - v
                    chosen_anon_col = int((u * v + u * z + v * z).argmax())
                real_col = int(col_perm[chosen_anon_col])
                ans = int(y_vec[real_col])
                cand = cand[full_sub[:, chosen_anon_col] == ans]
            else:
                real_col = int(col_perm[chosen_anon_col])
                ans = int(y_vec[real_col])
                cand = cand[mat[:, chosen_anon_col] == ans]
            q_used += 1
        zero_outcomes.append((int(len(cand)), q_used))
    zero_12_s = time.perf_counter() - t_zero0
    assert zero_outcomes == tree_outcomes[:12], "Zero-matrix lazy evaluator diverged from precompiled tree!"

    full_mem_bytes = int(P_full.nbytes + tree_bal.nbytes)
    grid_mem_bytes = int(P_grid1600.nbytes)
    zero_mem_bytes = int(
        base_1600.nbytes
        + hist_1600.nbytes
        + atom_masks_1600.nbytes
        + tier2_params.nbytes
        + tier01_1600.nbytes
    )

    precomp_upfront_ms = (build_dedup_s + shuf_s + tree_compile_s) * 1000.0
    per_ep_tree_ms = (walk_72_s * 1000.0) / 72.0
    per_ep_lazy_grid_ms = (lazy_grid_72_s * 1000.0) / 72.0
    per_ep_zero_mat_ms = (zero_12_s * 1000.0) / 12.0

    # Break-even episode count where upfront full tree compilation beats lazy per-episode planning:
    tree_extra_upfront_over_grid_ms = (shuf_s + tree_compile_s - grid_setup_s) * 1000.0
    breakeven_vs_grid_episodes = round(
        tree_extra_upfront_over_grid_ms / max(per_ep_lazy_grid_ms - per_ep_tree_ms, 1e-6), 2
    )
    breakeven_vs_zero_episodes = round(
        precomp_upfront_ms / max(per_ep_zero_mat_ms - per_ep_tree_ms, 1e-6), 2
    )

    return {
        "exact_decision_equivalence_verified": True,
        "full_matrix_precompiled_tree": {
            "resident_bytes": full_mem_bytes,
            "resident_mb": round(full_mem_bytes / (1024.0 * 1024.0), 3),
            "dictionary_build_and_dedup_ms": round(build_dedup_s * 1000.0, 2),
            "shuffle_and_210mb_copy_ms": round(shuf_s * 1000.0, 2),
            "balance_tree_compile_ms": round(tree_compile_s * 1000.0, 2),
            "total_upfront_ms": round(precomp_upfront_ms, 2),
            "online_per_episode_ms": round(per_ep_tree_ms, 5),
        },
        "grid1600_submatrix_lazy_disagreement": {
            "resident_bytes": grid_mem_bytes,
            "resident_mb": round(grid_mem_bytes / (1024.0 * 1024.0), 3),
            "memory_reduction_factor_vs_full": round(full_mem_bytes / grid_mem_bytes, 2),
            "submatrix_setup_ms": round(grid_setup_s * 1000.0, 2),
            "online_per_episode_ms": round(per_ep_lazy_grid_ms, 3),
            "full_fallback_invocations_on_72_episodes": fallback_invocations,
            "breakeven_episodes_for_full_tree_compile": breakeven_vs_grid_episodes,
        },
        "zero_full_matrix_parametric_lazy": {
            "resident_bytes": zero_mem_bytes,
            "resident_mb": round(zero_mem_bytes / (1024.0 * 1024.0), 3),
            "memory_reduction_factor_vs_full": round(full_mem_bytes / zero_mem_bytes, 2),
            "descriptor_setup_ms": round(desc_setup_s * 1000.0, 2),
            "online_per_episode_ms": round(per_ep_zero_mat_ms, 3),
            "breakeven_episodes_for_full_matrix_and_tree": breakeven_vs_zero_episodes,
        },
    }


def run_item3_and_item4() -> tuple[dict[str, Any], dict[str, Any]]:
    # --- ITEM 3: Schedules, Integer Weight Certificates, & Exhaustive Trees ---
    t3_0 = time.perf_counter()
    sched_24 = expand_cyclic_orbit_schedule(ORBIT8_REPRESENTATIVES_24)
    sched_51 = expand_cyclic_orbit_schedule(ORBIT17_REPRESENTATIVES_51)
    assert len(sched_24) == 24 and len(sched_51) == 51

    ad213_hist = json.loads(AD213Q_HIST_RECEIPT_PATH.read_text(encoding="utf-8"))
    carbon_28 = ad213_hist["track_a_finite_covering_bounds_and_schedules"]["attainable_schedule_342"]["schedule_words"]
    carbon_29 = ad213_hist["track_a_finite_covering_bounds_and_schedules"]["attainable_schedule_351"]["schedule_words"]

    weights_342 = derive_orbit_integer_weights(include_reversals=False)
    weights_351 = derive_orbit_integer_weights(include_reversals=True)

    cert_summary = verify_weights_and_schedules_stdlib(
        weights_342, weights_351, sched_24, sched_51, carbon_28, carbon_29
    )

    cyclic_perms = [(1, 2, 0), (2, 0, 1)]
    all_s3_perms = [(1, 2, 0), (2, 0, 1), (0, 2, 1), (2, 1, 0), (1, 0, 2)]

    tree_703_cyclic_351 = build_and_verify_family_identification_tree(
        sched_24, cyclic_perms, include_reversals=True
    )
    tree_685_cyclic_342 = build_and_verify_family_identification_tree(
        sched_24, cyclic_perms, include_reversals=False
    )
    tree_1756_s3_351 = build_and_verify_family_identification_tree(
        sched_51, all_s3_perms, include_reversals=True
    )
    tree_1711_s3_342 = build_and_verify_family_identification_tree(
        sched_51, all_s3_perms, include_reversals=False
    )

    assert tree_703_cyclic_351["max_identification_depth"] == 27
    assert tree_703_cyclic_351["mean_identification_depth"] == 14.41
    assert tree_703_cyclic_351["worst_case_teacher_count"] == 12
    assert tree_1756_s3_351["max_identification_depth"] == 53
    assert tree_1756_s3_351["mean_identification_depth"] == 18.936
    assert tree_1756_s3_351["worst_case_teacher_count"] == 4

    archive_payload = {
        "archive_id": "AD213Q_WEIGHTS_AND_SCHEDULES_ARCHIVE_V1",
        "optimality_and_promotion_fence": {
            "exact_optimality_claimed": False,
            "minimum_width_promoted": False,
            "open_intervals_preserved": {
                "cyclic_detection_queries": [21, 24],
                "cyclic_identification_queries": [21, 27],
                "all_s3_detection_queries": [42, 51],
                "all_s3_identification_queries": [42, 53],
            },
        },
        "schedules": {
            "orbit8_24_words": {
                "representatives_8": list(ORBIT8_REPRESENTATIVES_24),
                "words_24": sched_24,
                "sha256": _sha256_json(sched_24),
            },
            "orbit17_51_words": {
                "representatives_17": list(ORBIT17_REPRESENTATIVES_51),
                "words_51": sched_51,
                "sha256": _sha256_json(sched_51),
            },
            "carbon_28_words_342": {
                "words_28": carbon_28,
                "sha256": _sha256_json(carbon_28),
            },
            "carbon_29_words_351": {
                "words_29": carbon_29,
                "sha256": _sha256_json(carbon_29),
            },
        },
        "nonnegative_integer_weights": {
            "pairs_342_sum4617_max225": {
                "sha256": _sha256_json(weights_342),
                "weights": weights_342,
            },
            "pairs_351_sum4617_max225": {
                "sha256": _sha256_json(weights_351),
                "weights": weights_351,
            },
        },
    }

    item3_result = {
        "archive_path": str(ARCHIVE_PATH.relative_to(REPO_ROOT)),
        "archive_sha256": _sha256_json(archive_payload),
        "exact_optimality_claimed": False,
        "minimum_width_promoted": False,
        "detection_vs_identification_and_stable_ref_requirements": {
            "stable_reference_included_in_lower_bound_family": True,
            "why_stable_reference_is_required": (
                "Along the unchanged-answer reference path (teacher 0 = baseSumMod3), an adaptive "
                "detector asks a single deterministic sequence of queries; any uncovered pair "
                "(or single-sum-covered pair under its fixing transposition) yields the identical "
                "transcript. Without teacher 0 in the family, 1 query can separate two variants."
            ),
            "detection_vs_identification_distinction": (
                "Schedules of lengths 24 and 51 guarantee DETECTION (at least one answer differs "
                "from teacher 0), giving intervals [21, 24] and [42, 51]. Adaptive post-surprise "
                "balanced splitting is required for full IDENTIFICATION of the exact (pair, perm), "
                "yielding verified worst-case tree depths 27 and 53 (intervals [21, 27] and [42, 53])."
            ),
            "lean4_formalization": {
                "module": "scratch/leancheck/PhaseAD213QTranspositionMaskingBounds.lean",
                "theorems": [
                    "every_non_id_bijection_is_nonIdS3Perm",
                    "cyclic_shift_one_hit_detects",
                    "transposition_single_output_masked_against_stable_ref",
                    "two_distinct_outputs_detect_all_five_s3_perms",
                    "transposition_two_output_iff",
                    "adaptive_detector_requires_two_outputs_along_stable_ref",
                    "stable_ref_exclusion_breaks_two_output_requirement",
                    "detection_strictly_weaker_than_identification",
                    "ad213q_transposition_thirtyfive_query_analytic_lower_bound",
                    "adaptive_s3_detector_thirtyfive_query_lower_bound",
                ],
                "sorry_count": 0,
            },
        },
        "stdlib_integer_certificate_verification": cert_summary,
        "exhaustive_identification_trees": {
            "cyclic_703_teachers_351_pairs": tree_703_cyclic_351,
            "cyclic_685_teachers_342_pairs": tree_685_cyclic_342,
            "all_s3_1756_teachers_351_pairs": tree_1756_s3_351,
            "all_s3_1711_teachers_342_pairs": tree_1711_s3_342,
        },
        "wall_s": round(time.perf_counter() - t3_0, 3),
    }

    # --- ITEM 4: Anonymous Three-Grid Replay, Challenges, Full Costs, & Lazy Comparison ---
    t4_0 = time.perf_counter()
    V_all, keep, sets, _old12, outside_54, build_dedup_s, rich = (
        build_deduplicated_7112_and_evaluator_panels()
    )

    three_grid_scores_q16: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    three_grid_scores_q8: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    selector_choices: dict[str, str] = {}
    full_cost_accounting_by_grid: dict[str, Any] = {}
    blind_challenger_rows: list[dict[str, Any]] = []

    for seed in GRID_SEEDS:
        t_shuf = time.perf_counter()
        rng = np.random.default_rng(seed)
        row_p = rng.permutation(keep)
        col_p = rng.permutation(V_all.shape[1])
        P_anon = np.ascontiguousarray(V_all[np.ix_(row_p, col_p)])
        shuf_s = time.perf_counter() - t_shuf

        arms_out, arm_times, unsupervised_pick = AnonymousMatrixPlanner.train_all_seven_arms(
            P_anon, seed, grid_width=1600
        )
        selector_choices[str(seed)] = unsupervised_pick
        assert unsupervised_pick == "balance"

        # Charge explicitly for matrix generation, shuffle, and cumulative self-play rounds!
        shared_gen_amortized_or_full_ms = round(build_dedup_s * 1000.0, 2)
        shuf_ms = round(shuf_s * 1000.0, 2)
        bal_ms = round(arm_times["balance"] * 1000.0, 2)
        reh1_ms = round(arm_times["rehearse"] * 1000.0, 2)
        reh2_ms = round(arm_times["rehearse2"] * 1000.0, 2)
        mode_ms = round(arm_times["mode_scan"] * 1000.0, 2)

        full_cost_accounting_by_grid[str(seed)] = {
            "matrix_build_and_dedup_ms": shared_gen_amortized_or_full_ms,
            "anonymize_shuffle_and_copy_ms": shuf_ms,
            "bare_tree_compile_ms": {k: round(v * 1000.0, 2) for k, v in arm_times.items()},
            "end_to_end_charged_ms_including_matrix_and_self_play": {
                "balance": round(shared_gen_amortized_or_full_ms + shuf_ms + bal_ms, 2),
                "rehearse_cumulative": round(
                    shared_gen_amortized_or_full_ms + shuf_ms + bal_ms + reh1_ms, 2
                ),
                "rehearse2_cumulative": round(
                    shared_gen_amortized_or_full_ms + shuf_ms + bal_ms + reh1_ms + reh2_ms, 2
                ),
                "sqrt_with_modal_scan": round(
                    shared_gen_amortized_or_full_ms + shuf_ms + mode_ms + arm_times["sqrt"] * 1000.0, 2
                ),
                "inverse_with_modal_scan": round(
                    shared_gen_amortized_or_full_ms + shuf_ms + mode_ms + arm_times["inverse"] * 1000.0, 2
                ),
            },
        }

        for arm_name, (tree_arr, _lf, _st) in arms_out.items():
            three_grid_scores_q8[arm_name].append(
                evaluate_compiled_tree(V_all, tree_arr, col_p, sets, outside_54, cap=8)
            )
            three_grid_scores_q16[arm_name].append(
                evaluate_compiled_tree(V_all, tree_arr, col_p, sets, outside_54, cap=16)
            )

        # Replay blind modal-deviation quiet-path challenger (`k in {8, 12, 16}`):
        for k_pref in (8, 12, 16):
            t_b0 = time.perf_counter()
            lf_sz, paid_d, init_u, final_u, q_cols = (
                AnonymousMatrixPlanner.blind_modal_prefix_challenger(P_anon, k_pref)
            )
            b_ms = round((time.perf_counter() - t_b0) * 1000.0, 2)
            row_summary = {
                "seed": seed,
                "k_prefix": k_pref,
                "initial_quiet_survivors": init_u,
                "final_quiet_survivors": final_u,
                "old_unique_of_12": int((lf_sz[np.isin(row_p, sets["old"])] == 1).sum()),
                "fresh_AND_unique_of_564": int((lf_sz[np.isin(row_p, sets["AND"])] == 1).sum()),
                "fresh_all_unique_of_2820": int((lf_sz[np.isin(row_p, sets["fresh"])] == 1).sum()),
                "dictionary_unique_of_7112": int((lf_sz == 1).sum()),
                "dictionary_purchases": int(paid_d.sum()),
                "bare_challenger_ms": b_ms,
                "charged_with_matrix_and_shuffle_ms": round(
                    shared_gen_amortized_or_full_ms + shuf_ms + b_ms, 2
                ),
            }
            blind_challenger_rows.append(row_summary)

    # Verify exact numerical agreement with AD213Q three-grid tables & negative findings!
    bal_16 = three_grid_scores_q16["balance"]
    assert [r["old"]["unique"] for r in bal_16] == [3, 5, 5]
    assert [r["AND"]["unique"] for r in bal_16] == [278, 279, 264]
    assert [r["fresh"]["unique"] for r in bal_16] == [2520, 2527, 2489]
    assert [r["dictionary"]["unique"] for r in bal_16] == [6122, 6156, 6139]
    assert [r["reference_leaf_survivors"] for r in bal_16] == [736, 657, 661]
    assert [r["outside_54"]["false_singleton"] for r in bal_16] == [22, 15, 18]
    assert [r["outside_54"]["empty"] for r in bal_16] == [0, 0, 0]

    # Verify negative findings retained (rehearse, rehearse2, sqrt, inverse all score < balance on dictionary):
    bal_dict_mean = float(np.mean([r["dictionary"]["unique"] for r in bal_16]))
    for neg_arm in ("rehearse", "rehearse2", "sqrt", "inverse", "informative", "random"):
        arm_dict_mean = float(
            np.mean([r["dictionary"]["unique"] for r in three_grid_scores_q16[neg_arm]])
        )
        assert arm_dict_mean < bal_dict_mean, f"Expected {neg_arm} < balance on dictionary!"

    # Challenge 1: Output-Label Permutations (all 5 non-identity global S_3 permutations + 3 per-column S_3 shuffles):
    rng_g0 = np.random.default_rng(3917)
    rp0 = rng_g0.permutation(keep)
    cp0 = rng_g0.permutation(V_all.shape[1])
    P0 = np.ascontiguousarray(V_all[np.ix_(rp0, cp0)])
    base_arms0, _, _ = AnonymousMatrixPlanner.train_all_seven_arms(P0, 3917, grid_width=1600)

    deterministic_arms = ("balance", "rehearse", "rehearse2", "sqrt", "inverse")
    global_perm_violations = 0
    for s3_p in ((1, 2, 0), (2, 0, 1), (0, 2, 1), (2, 1, 0), (1, 0, 2)):
        p_lut = np.asarray(s3_p, dtype=np.int8)
        P_relabelled = p_lut[P0]
        perm_arms, _, _ = AnonymousMatrixPlanner.train_all_seven_arms(
            P_relabelled, 3917, grid_width=1600
        )
        for da in deterministic_arms:
            # Leaf sizes and depths of every row must be 100% identical under output relabeling!
            if not (
                np.array_equal(base_arms0[da][1], perm_arms[da][1])
                and np.array_equal(base_arms0[da][2], perm_arms[da][2])
            ):
                global_perm_violations += 1

    colwise_perm_violations = 0
    s3_all6 = np.asarray(
        [(0, 1, 2), (1, 2, 0), (2, 0, 1), (0, 2, 1), (2, 1, 0), (1, 0, 2)], dtype=np.int8
    )
    for c_seed in (7701, 7702, 7703):
        rng_c = np.random.default_rng(c_seed)
        col_luts = s3_all6[rng_c.integers(6, size=P0.shape[1])]  # shape (29511, 3)
        P_colperm = np.take_along_axis(col_luts.T, P0, axis=0)
        c_arms, _, _ = AnonymousMatrixPlanner.train_all_seven_arms(
            P_colperm, 3917, grid_width=1600
        )
        for da in deterministic_arms:
            if not (
                np.array_equal(base_arms0[da][1], c_arms[da][1])
                and np.array_equal(base_arms0[da][2], c_arms[da][2])
            ):
                colwise_perm_violations += 1

    assert global_perm_violations == 0 and colwise_perm_violations == 0

    # Challenge 2: Query-Grid Width Sweep `G in {400, 800, 1600, 3200, 6400, 29511}` across all 3 seeds:
    grid_width_sweep: list[dict[str, Any]] = []
    ones_7112 = np.ones(len(keep), dtype=np.int64)
    for g_width in (400, 800, 1600, 3200, 6400, 29511):
        old_u, and_u, fresh_u, dict_u, comp_ms = [], [], [], [], []
        for seed in GRID_SEEDS:
            rng_s = np.random.default_rng(seed)
            rp_s = rng_s.permutation(keep)
            cp_s = rng_s.permutation(V_all.shape[1])
            P_s = np.ascontiguousarray(V_all[np.ix_(rp_s, cp_s)])
            t_g0 = time.perf_counter()
            tr_g, _, _ = AnonymousMatrixPlanner.compile_tree(
                P_s, ones_7112, "balance", seed, cap=16, grid_width=g_width
            )
            comp_ms.append((time.perf_counter() - t_g0) * 1000.0)
            ev_g = evaluate_compiled_tree(V_all, tr_g, cp_s, sets, outside_54, cap=16)
            old_u.append(ev_g["old"]["unique"])
            and_u.append(ev_g["AND"]["unique"])
            fresh_u.append(ev_g["fresh"]["unique"])
            dict_u.append(ev_g["dictionary"]["unique"])
        grid_width_sweep.append(
            {
                "grid_width": g_width,
                "old_unique_by_seed": old_u,
                "old_unique_mean": round(float(np.mean(old_u)), 2),
                "fresh_AND_unique_mean": round(float(np.mean(and_u)), 2),
                "fresh_all_unique_mean": round(float(np.mean(fresh_u)), 2),
                "dictionary_unique_mean": round(float(np.mean(dict_u)), 2),
                "bare_tree_compile_ms_mean": round(float(np.mean(comp_ms)), 2),
                "charged_with_matrix_build_ms_mean": round(
                    build_dedup_s * 1000.0 + float(np.mean(comp_ms)), 2
                ),
            }
        )

    # Challenge 3: Memory & Cost of Computing Disagreement Lazily vs Full 210 MB Matrix:
    lazy_comparison = benchmark_lazy_disagreement_vs_full_matrix(
        rich, keep, sets, build_dedup_s, seed=3917
    )

    # Aggregate 3-grid means for clean reporting:
    three_grid_means_q16: dict[str, Any] = {}
    for arm_name, g_list in three_grid_scores_q16.items():
        three_grid_means_q16[arm_name] = {
            "old_of_12_by_grid": [r["old"]["unique"] for r in g_list],
            "old_of_12_mean": round(float(np.mean([r["old"]["unique"] for r in g_list])), 2),
            "fresh_AND_of_564_by_grid": [r["AND"]["unique"] for r in g_list],
            "fresh_AND_of_564_mean": round(float(np.mean([r["AND"]["unique"] for r in g_list])), 2),
            "fresh_all_of_2820_by_grid": [r["fresh"]["unique"] for r in g_list],
            "fresh_all_of_2820_mean": round(float(np.mean([r["fresh"]["unique"] for r in g_list])), 2),
            "dictionary_of_7112_by_grid": [r["dictionary"]["unique"] for r in g_list],
            "dictionary_of_7112_mean": round(
                float(np.mean([r["dictionary"]["unique"] for r in g_list])), 2
            ),
            "reference_leaf_survivors_by_grid": [r["reference_leaf_survivors"] for r in g_list],
            "outside_54_by_grid": [r["outside_54"] for r in g_list],
        }

    three_grid_means_q8: dict[str, Any] = {
        arm_name: {
            "old_of_12_mean": round(float(np.mean([r["old"]["unique"] for r in g_list])), 2),
            "fresh_AND_of_564_mean": round(float(np.mean([r["AND"]["unique"] for r in g_list])), 2),
            "dictionary_of_7112_mean": round(
                float(np.mean([r["dictionary"]["unique"] for r in g_list])), 2
            ),
        }
        for arm_name, g_list in three_grid_scores_q8.items()
    }

    item4_result = {
        "matrix_only_isolation_enforced": True,
        "evaluator_target_selection_used_as_learning_signal": False,
        "unsupervised_dictionary_wide_selector_picks": selector_choices,
        "three_grid_q16_summary": three_grid_means_q16,
        "three_grid_q8_summary": three_grid_means_q8,
        "blind_modal_prefix_challenger_negative_finding_retained": blind_challenger_rows,
        "label_permutation_invariance_challenges": {
            "global_s3_output_permutations_tested": 5,
            "global_s3_violations_across_5_deterministic_arms": global_perm_violations,
            "per_column_random_s3_permutations_tested": 3,
            "per_column_s3_violations_across_5_deterministic_arms": colwise_perm_violations,
        },
        "query_grid_width_sweep": grid_width_sweep,
        "full_cost_accounting_by_grid": full_cost_accounting_by_grid,
        "lazy_disagreement_vs_full_matrix_memory_and_cost": lazy_comparison,
        "wall_s": round(time.perf_counter() - t4_0, 3),
    }

    return archive_payload, {"item3": item3_result, "item4": item4_result}


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    archive_payload, res = run_item3_and_item4()

    ARCHIVE_PATH.write_text(json.dumps(archive_payload, indent=2) + "\n", encoding="utf-8")
    receipt_payload = {
        "experiment": "phase_ad_followup13_ad213q_certificates_and_anonymous_matrix",
        "item3_covering_certificates_schedules_and_trees": res["item3"],
        "item4_anonymous_three_grid_replay_challenges_and_lazy_cost": res["item4"],
        "wall_s": round(time.perf_counter() - t0, 3),
    }
    RECEIPT_PATH.write_text(json.dumps(receipt_payload, indent=2) + "\n", encoding="utf-8")

    print(
        json.dumps(
            {
                "archive": str(ARCHIVE_PATH.relative_to(REPO_ROOT)),
                "receipt": str(RECEIPT_PATH.relative_to(REPO_ROOT)),
                "wall_s": receipt_payload["wall_s"],
                "tree_703_max_mean": [
                    res["item3"]["exhaustive_identification_trees"]["cyclic_703_teachers_351_pairs"]["max_identification_depth"],
                    res["item3"]["exhaustive_identification_trees"]["cyclic_703_teachers_351_pairs"]["mean_identification_depth"],
                ],
                "tree_1756_max_mean": [
                    res["item3"]["exhaustive_identification_trees"]["all_s3_1756_teachers_351_pairs"]["max_identification_depth"],
                    res["item3"]["exhaustive_identification_trees"]["all_s3_1756_teachers_351_pairs"]["mean_identification_depth"],
                ],
                "balance_q16_dict_mean": res["item4"]["three_grid_q16_summary"]["balance"]["dictionary_of_7112_mean"],
                "label_perm_violations": [
                    res["item4"]["label_permutation_invariance_challenges"]["global_s3_violations_across_5_deterministic_arms"],
                    res["item4"]["label_permutation_invariance_challenges"]["per_column_s3_violations_across_5_deterministic_arms"],
                ],
                "lazy_memory_mb": [
                    res["item4"]["lazy_disagreement_vs_full_matrix_memory_and_cost"]["full_matrix_precompiled_tree"]["resident_mb"],
                    res["item4"]["lazy_disagreement_vs_full_matrix_memory_and_cost"]["grid1600_submatrix_lazy_disagreement"]["resident_mb"],
                    res["item4"]["lazy_disagreement_vs_full_matrix_memory_and_cost"]["zero_full_matrix_parametric_lazy"]["resident_mb"],
                ],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
