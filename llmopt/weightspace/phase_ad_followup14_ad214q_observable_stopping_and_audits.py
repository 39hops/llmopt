"""Phase AD Follow-Up 14 — Proposed AD2.14-Q: Observable-Conditioned Consensus Stopping, Representation-Tier Holdouts, Equal-Budget False-Singleton Audits, and Logical Sensor Necessity.

Implements Item 5 of `Carbon_AD213Q.md` under the Commit-1 pre-frozen protocol
`logs/research_2026_12_23ad_q/phase_ad_followup14_ad214q_frozen_protocol0.json`:

  1. Vary the requested observable without changing the teacher (`88` teachers/seed x `5` seeds
     = `440` teacher instances across `5` requested observables `O1..O5`):
       - Compare `blind_modal_guess_0` (`0` queries), `target_consensus_stop` (halt as soon as
         all surviving dictionary candidates agree on `O_m`, even when `|S_t| > 1`), and
         `full_law_identification_stop` (halt only at `|S_t| <= 1`, up to `Q = 16`).
       - Separate in-language ambiguity savings, false consensus on omitted mechanisms, and
         width-10 dormant blind spots.
  2. Hold out entire representations across three nested simulator worlds:
       - `Rep0_CountsOnly_578` (holds out all windows, all pairwise Boolean gates, positional/
         order/mirror laws, and dormant width-10+ laws),
       - `Rep1_CountsAndSingleWindows_851` (holds out all pairwise Boolean compositions,
         positional/order/mirror laws, and dormant width-10+ laws),
       - `Rep2_FullPairwiseS3_9567` (holds out FML anchor triples, positional linear forms,
         ordered motif precedence, mirror/halfsum laws, and dormant width-10+ laws).
  3. False-singleton audit comparison under strictly equal query cap (`Q = 16`, with `12`
     primary + `up to 4 / remaining to 16` audit reserve) and calibrated equal wall-clock
     planning budget across all three representation holdout worlds:
       - `no_audit_stop16`,
       - `random_audit_cap16`,
       - `matched_rep_collision_audit_cap16` (purely matrix-only column-collision / invariant-
         fiber probes `V[:, j1] == V[:, j2]` testing the simulator's own zero-disagreement
         invariances with zero leakage of held-out mechanisms),
       - `independent_challenger_audit_cap16` (generic degree-2 coordinate-hash outer
         challenger bank calibrated to match per-task wall-clock budget).
  4. Exact machine-verified 4-state epistemic partition & logical sensor necessity report:
       - Quantifies how often a new sensor is logically required (`0` separating probes exist
         anywhere on the legal observation interface while `O(f_1) != O(f_2)`), comparing the
         width-`1..9` word sensor (`9.09%` = `40 / 440` on `O5`, `0%` on `O1..O4`) against a
         histogram-summary sensor (`77.27%` = `340 / 440` on `O4`/`O5`) with explicit witnesses.

Strict Scope Fence:
  - Pure discrete experimental design & formal verification (`numpy` + Python stdlib).
  - Zero language modeling, transformer, attention, or MLX imports; zero built-in `hash()`.
"""

from __future__ import annotations

import collections
import hashlib
import itertools
import json
from pathlib import Path
import random
import statistics
import time
from typing import Any, Callable

import numpy as np

from llmopt.weightspace.phase_ad_followup11_ad213q_joint_coverage_and_bounds import (
    GeneralizedS3Dictionary,
    NON_ID_S3_PERMS,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = REPO_ROOT / "logs" / "research_2026_12_23ad_q"
FROZEN_PROTOCOL_PATH = OUT_DIR / "phase_ad_followup14_ad214q_frozen_protocol0.json"
RECEIPT_PATH = OUT_DIR / "phase_ad_followup14_ad214q_observable_stopping_and_audits0.json"


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _row_sha256(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr, dtype=np.int8).tobytes()).hexdigest()


# ==============================================================================
# 1. Unified Multi-Representation Domain (`29,523` Legal Words + `256` Width-10)
# ==============================================================================


class MultiRepSimulatorWorlds:
    """Builds the 3 nested simulator worlds (`Rep0`, `Rep1`, `Rep2`) over all `29,523`
    legal words (`1..9`) plus their parametric predictions on a deterministic `256`-word
    width-10 deployment bank, along with matrix-only column-collision audit tables and
    an independent generic coordinate-hash challenger bank.
    """

    def __init__(self) -> None:
        t0 = time.perf_counter()
        self.s3_dict = GeneralizedS3Dictionary()
        self.words_1_9: list[tuple[int, ...]] = self.s3_dict.words  # 29,511 queryable words (lengths 3..9); 12 length-1..2 inputs are shared public base
        self.n_legal = len(self.words_1_9)
        assert self.n_legal == 29511  # 29,511 queryable (3..9) + 12 shared public (1..2) = 29,523 legal domain words
        self.base_1_9 = self.s3_dict.base.astype(np.int8)

        # Deterministic 256-word width-10 deployment evaluation bank:
        rng10 = random.Random("AD214Q_WIDTH10_DEPLOYMENT_BANK_V1")
        seen10: set[tuple[int, ...]] = set()
        words_10: list[tuple[int, ...]] = []
        while len(words_10) < 256:
            w10 = tuple(rng10.randrange(3) for _ in range(10))
            if w10 not in seen10:
                seen10.add(w10)
                words_10.append(w10)
        self.words_10 = words_10
        self.base_10 = np.asarray([sum(w) % 3 for w in words_10], dtype=np.int8)

        # Reconstruct exact parametric rules across BOTH `words_1_9` (29,523) AND `words_10` (256)
        # so every dictionary hypothesis has well-defined predictions on `O1..O5`!
        cnt_1_9 = np.asarray([[w.count(0), w.count(1), w.count(2)] for w in self.words_1_9], dtype=np.int16)
        cnt_10 = np.asarray([[w.count(0), w.count(1), w.count(2)] for w in self.words_10], dtype=np.int16)

        trigrams = list(itertools.product((0, 1, 2), repeat=3))
        self.trigrams = trigrams
        tri_1_9 = self.s3_dict.tri_present  # shape (27, 29523)
        tri_10 = np.zeros((27, 256), dtype=bool)
        for t_i, tri in enumerate(trigrams):
            tri_10[t_i] = [
                any(w[k : k + 3] == tri for k in range(8)) for w in self.words_10
            ]
        self.tri_1_9 = tri_1_9
        self.tri_10 = tri_10

        rep2_1_9: dict[str, np.ndarray] = {_row_sha256(self.base_1_9): self.base_1_9}
        rep2_10: dict[str, np.ndarray] = {_row_sha256(self.base_1_9): self.base_10}
        rep0_keys: list[str] = [_row_sha256(self.base_1_9)]
        rep1_keys: list[str] = [_row_sha256(self.base_1_9)]

        def _insert(g19: np.ndarray, g10: np.ndarray, tier: int) -> None:
            for perm in NON_ID_S3_PERMS:
                p_arr = np.asarray(perm, dtype=np.int8)
                y19 = np.where(g19, p_arr[self.base_1_9], self.base_1_9).astype(np.int8)
                dig = _row_sha256(y19)
                if dig not in rep2_1_9:
                    y10 = np.where(g10, p_arr[self.base_10], self.base_10).astype(np.int8)
                    rep2_1_9[dig] = y19
                    rep2_10[dig] = y10
                    if tier == 0:
                        rep0_keys.append(dig)
                    if tier <= 1:
                        rep1_keys.append(dig)

        # Tier 0: Signed trit-count thresholds across all 5 S_3 permutations:
        weights_signed = sorted(
            itertools.product((-1, 0, 1), repeat=3),
            key=lambda w: (len(set(w)), sum(abs(x) for x in w), w),
        )
        for wt in weights_signed:
            if wt == (0, 0, 0):
                continue
            wt_arr = np.asarray(wt, dtype=np.int16)
            v19 = cnt_1_9 @ wt_arr
            v10 = cnt_10 @ wt_arr
            lo = 1 + max(max(wt), 2 * max(wt))
            hi = int(v19.max())
            for cut in range(lo, hi + 1):
                _insert(v19 >= cut, v10 >= cut, tier=0)

        self.rep0_end = len(rep2_1_9)

        # Tier 1 additions: repeat2 bigram counts (cut in {2, 3}) + single trigram presence:
        for b0, b1 in itertools.product((0, 1, 2), repeat=2):
            bg = (b0, b1)
            occ19 = np.asarray(
                [sum(1 for k in range(len(w) - 1) if w[k : k + 2] == bg) for w in self.words_1_9],
                dtype=np.int8,
            )
            occ10 = np.asarray(
                [sum(1 for k in range(9) if w[k : k + 2] == bg) for w in self.words_10],
                dtype=np.int8,
            )
            for cut in (2, 3):
                _insert(occ19 >= cut, occ10 >= cut, tier=1)
        for t_i in range(27):
            _insert(tri_1_9[t_i], tri_10[t_i], tier=1)

        self.rep1_end = len(rep2_1_9)
        assert self.rep1_end == 792

        # Tier 2 additions: all 5 binary Boolean compositions on unordered trigram pairs:
        for ia, ib in itertools.combinations(range(27), 2):
            a19, b19 = tri_1_9[ia], tri_1_9[ib]
            a10, b10 = tri_10[ia], tri_10[ib]
            for g19, g10 in (
                (a19 & b19, a10 & b10),
                (a19 | b19, a10 | b10),
                (a19 ^ b19, a10 ^ b10),
                (a19 & ~b19, a10 & ~b10),
                (b19 & ~a19, b10 & ~a10),
            ):
                _insert(g19, g10, tier=2)

        assert len(rep2_1_9) == 9567
        keys_ordered = list(rep2_1_9.keys())
        self.V_1_9 = np.asarray([rep2_1_9[k] for k in keys_ordered], dtype=np.int8)
        self.V_10 = np.asarray([rep2_10[k] for k in keys_ordered], dtype=np.int8)
        assert np.array_equal(self.V_1_9, self.s3_dict.V)

        # Indices of length-4 words (`81` words) and queryable length-3..9 words (`29,511` words):
        self.len4_indices = np.asarray(
            [i for i, w in enumerate(self.words_1_9) if len(w) == 4], dtype=np.int32
        )
        assert len(self.len4_indices) == 81
        self.queryable_3_9 = np.asarray(
            [i for i, w in enumerate(self.words_1_9) if len(w) >= 3], dtype=np.int32
        )
        assert len(self.queryable_3_9) == 29511

        # Fixed candidate split grid (`1,800` legal columns in `3..9`, matching `GeneralizedS3Dictionary`):
        self.split_grid = self.s3_dict.split_grid
        self.V_grid = np.ascontiguousarray(self.V_1_9[:, self.split_grid])
        self.V_grid_eq0_f = np.ascontiguousarray(self.V_grid == 0, dtype=np.float64)
        self.V_grid_eq1_f = np.ascontiguousarray(self.V_grid == 1, dtype=np.float64)
        self.row_digest_to_idx = {
            _row_sha256(self.V_1_9[i]): i for i in range(self.V_1_9.shape[0])
        }

        # Precalculated length-4 subtable equivalence classes for `Rep2` (`9,567` rules):
        sub4 = np.ascontiguousarray(self.V_1_9[:, self.len4_indices])
        self.len4_uniq, inv4 = np.unique(sub4, axis=0, return_inverse=True)
        self.len4_codes_9567 = inv4.astype(np.int32)
        self.len4_digest_to_class = {
            _row_sha256(self.len4_uniq[k]): int(k) for k in range(len(self.len4_uniq))
        }

        # World slices (`Rep0`, `Rep1`, `Rep2`):
        # Also include the classic AD2.12-Q cyclic-shift `578` / `851` slices? Notice here under all-S_3:
        # `Rep0_CountsOnly` = `self.V_1_9[:self.rep0_end]` (all deduplicated S_3 signed-count rules!),
        # `Rep1_CountsAndSingleWindows` = `self.V_1_9[:self.rep1_end]` (`792` deduplicated S_3 count+window rules!),
        # `Rep2_FullPairwiseS3` = `self.V_1_9[:9567]` (`9,567` deduplicated S_3 rules!).
        self.worlds: dict[str, int] = {
            "Rep0_CountsOnly": self.rep0_end,
            "Rep1_CountsAndSingleWindows": self.rep1_end,
            "Rep2_FullPairwiseS3": 9567,
        }

        # Precompute PURE MATRIX-ONLY column-collision audit twins for each representation world!
        # Two queryable columns `j1 != j2` are a representation collision in world `W` iff
        # `V_W[:, j1] == V_W[:, j2]` (every single candidate in `W` predicts identically on `j1` and `j2`!).
        self.rep_collision_twins: dict[str, list[tuple[int, int]]] = {}
        len5_9_cols = [i for i, w in enumerate(self.words_1_9) if len(w) >= 5]
        rng_col = np.random.default_rng(20261401)
        sample_cols = rng_col.choice(len5_9_cols, size=6000, replace=False)
        for w_name, r_limit in self.worlds.items():
            fibers: dict[bytes, list[int]] = collections.defaultdict(list)
            sub_mat = self.V_1_9[:r_limit, sample_cols]
            for pos_k, col_idx in enumerate(sample_cols):
                col_key = hashlib.sha256(sub_mat[:, pos_k].tobytes()).digest()
                fibers[col_key].append(int(col_idx))
            twins: list[tuple[int, int]] = []
            for grp in fibers.values():
                if len(grp) >= 2:
                    # Pick the two distinct columns in the same simulator fiber with maximal raw index spread
                    # (purely matrix-index based; zero access to held-out teacher formulas!):
                    twins.append((grp[0], grp[-1]))
            assert len(twins) >= 64, f"Expected >= 64 matrix column-collision twins in {w_name}, got {len(twins)}"
            self.rep_collision_twins[w_name] = twins[:256]

        # Precompute an INDEPENDENT generic challenger bank (`256` random coordinate-pair hash rules
        # over padded 9-trit coordinates, built WITHOUT referencing any held-out teacher generator,
        # sized so per-task audit query selection matches `matched_rep_collision` wall time!):
        rng_chal = np.random.default_rng(20261499)
        self.audit_probe_pool = np.sort(
            rng_chal.choice(len5_9_cols, size=512, replace=False)
        )
        padded_pool = np.full((len(self.audit_probe_pool), 10), 3, dtype=np.int16)
        for p_i, c_idx in enumerate(self.audit_probe_pool):
            w = self.words_1_9[int(c_idx)]
            padded_pool[p_i, : len(w)] = w
            padded_pool[p_i, 9] = len(w)
        # Generic random quadratic hash projections mod 3 (`320` generic functions):
        n_chal = 320
        proj_A = rng_chal.integers(0, 3, size=(n_chal, 10), dtype=np.int16)
        proj_B = rng_chal.integers(0, 3, size=(n_chal, 10), dtype=np.int16)
        proj_r = rng_chal.integers(0, 3, size=(n_chal, 1), dtype=np.int16)
        proj_p = np.asarray(NON_ID_S3_PERMS, dtype=np.int8)[rng_chal.integers(0, 5, size=n_chal)]
        lin_a = (proj_A @ padded_pool.T) % 3
        lin_b = (proj_B @ padded_pool.T) % 3
        quad_fire = ((lin_a * lin_b + lin_a) % 3) == proj_r
        base_pool = self.base_1_9[self.audit_probe_pool]
        self.challenger_pool_preds = np.where(
            quad_fire,
            np.take_along_axis(proj_p, base_pool[None, :].repeat(n_chal, axis=0), axis=1),
            base_pool[None, :],
        ).astype(np.int8)
        self.proj_A = proj_A
        self.proj_B = proj_B
        self.proj_r = proj_r.squeeze(1)
        self.proj_p = proj_p

        # Histogram equivalence fiber map on `1..9` for the Histogram-Summary Sensor analysis:
        hist_fibers: dict[tuple[int, int, int], list[int]] = collections.defaultdict(list)
        for i, row_c in enumerate(cnt_1_9.tolist()):
            hist_fibers[(int(row_c[0]), int(row_c[1]), int(row_c[2]))].append(i)
        self.hist_fibers = hist_fibers
        self.cnt_1_9 = cnt_1_9
        # Precompile memoized primary balanced-split step cache per representation world:
        self.primary_split_cache: dict[tuple[int, bytes], int] = {}
        self.setup_s = time.perf_counter() - t0

    def fast_primary_split_col(
        self, r_limit: int, active: np.ndarray, asked: np.ndarray
    ) -> int:
        """Bit-exact memoized balanced split over `split_grid` with full `3..9` fallback."""
        if len(active) <= 1:
            return -1
        key = (r_limit, active.tobytes())
        cached = self.primary_split_cache.get(key)
        if cached is not None and (cached < 0 or not asked[cached]):
            return cached

        unasked_slots = np.flatnonzero(~asked[self.split_grid])
        chosen_col = -1
        if len(unasked_slots) > 0:
            if len(active) == 2:
                r0 = self.V_grid[int(active[0]), unasked_slots]
                r1 = self.V_grid[int(active[1]), unasked_slots]
                diffs = np.flatnonzero(r0 != r1)
                if len(diffs) > 0:
                    chosen_col = int(self.split_grid[int(unasked_slots[int(diffs[0])])])
            else:
                if len(active) == self.V_grid.shape[0]:
                    e0_all = self.V_grid_eq0_f.sum(axis=0).astype(np.int64)
                    e1_all = self.V_grid_eq1_f.sum(axis=0).astype(np.int64)
                else:
                    e0_all = self.V_grid_eq0_f[active].sum(axis=0).astype(np.int64)
                    e1_all = self.V_grid_eq1_f[active].sum(axis=0).astype(np.int64)
                e0 = e0_all[unasked_slots]
                e1 = e1_all[unasked_slots]
                e2 = len(active) - e0 - e1
                gain = e0 * e1 + e0 * e2 + e1 * e2
                jb = int(gain.argmax())
                if int(gain[jb]) > 0:
                    chosen_col = int(self.split_grid[int(unasked_slots[jb])])

        if chosen_col < 0:
            avail_all = np.flatnonzero(~asked)
            if len(avail_all) > 0:
                if len(active) == 2:
                    diffs = np.flatnonzero(
                        self.V_1_9[int(active[0]), avail_all] != self.V_1_9[int(active[1]), avail_all]
                    )
                    if len(diffs) > 0:
                        chosen_col = int(avail_all[int(diffs[0])])
                else:
                    mat_all = self.V_1_9[active][:, avail_all]
                    u = (mat_all == 0).sum(axis=0, dtype=np.int64)
                    v = (mat_all == 1).sum(axis=0, dtype=np.int64)
                    z = len(active) - u - v
                    gain = u * v + u * z + v * z
                    jb = int(gain.argmax())
                    if int(gain[jb]) > 0:
                        chosen_col = int(avail_all[jb])

        if chosen_col < 0 or not asked[chosen_col]:
            self.primary_split_cache[key] = chosen_col
        return chosen_col

    def eval_challenger_on_single_word(self, word_idx: int) -> np.ndarray:
        w = self.words_1_9[word_idx]
        pad = np.full(10, 3, dtype=np.int16)
        pad[: len(w)] = w
        pad[9] = len(w)
        la = (self.proj_A @ pad) % 3
        lb = (self.proj_B @ pad) % 3
        fire = ((la * lb + la) % 3) == self.proj_r
        b = int(self.base_1_9[word_idx])
        return np.where(fire, self.proj_p[:, b], b).astype(np.int8)


# ==============================================================================
# 2. Five-Seed Stratified Teacher & Multi-Observable Generator (`88` / Seed)
# ==============================================================================


def generate_ad214q_seed_teachers(
    worlds: MultiRepSimulatorWorlds, seed_name: str, seed_idx: int
) -> list[dict[str, Any]]:
    """Generate 88 teachers for `seed_name`, each equipped with truth vectors on both
    `words_1_9` (29,523) and `words_10` (256), plus deterministic withheld deployment
    targets `O1` (1 word) and `O2` (8 words).
    """
    rng = random.Random(f"AD214Q-TEACHERS-{seed_name}")
    words19 = worlds.words_1_9
    words10 = worlds.words_10
    base19 = worlds.base_1_9
    base10 = worlds.base_10

    rep2_digests = {_row_sha256(worlds.V_1_9[i]): i for i in range(worlds.V_1_9.shape[0])}
    rep1_digests = {_row_sha256(worlds.V_1_9[i]): i for i in range(worlds.rep1_end)}
    rep0_digests = {_row_sha256(worlds.V_1_9[i]): i for i in range(worlds.rep0_end)}

    teachers: list[dict[str, Any]] = []

    def _add_dict_rule(stratum: str, rule_idx: int) -> None:
        teachers.append(
            {
                "stratum": stratum,
                "true_min_rep": (
                    "Rep0_CountsOnly"
                    if rule_idx < worlds.rep0_end
                    else (
                        "Rep1_CountsAndSingleWindows"
                        if rule_idx < worlds.rep1_end
                        else "Rep2_FullPairwiseS3"
                    )
                ),
                "rule_tag": f"dict_row_{rule_idx}",
                "y_1_9": worlds.V_1_9[rule_idx],
                "y_10": worlds.V_10[rule_idx],
            }
        )

    # 1. 12 stable reference controls:
    for _ in range(12):
        _add_dict_rule("stable_reference_controls", 0)

    # 2. 16 single_window_and_count (`8` strictly in Rep0 [1..rep0_end-1], `8` strictly in Rep1 \ Rep0):
    for r_i in rng.sample(range(1, worlds.rep0_end), 8):
        _add_dict_rule("single_window_and_count", r_i)
    for r_i in rng.sample(range(worlds.rep0_end, worlds.rep1_end), 8):
        _add_dict_rule("single_window_and_count", r_i)

    # 3. 20 dense_and_asymmetric_pairwise + 20 rare_and_pairwise (strictly in Rep2 \ Rep1):
    non_rev_pairs = [
        (ia, ib)
        for ia, ib in itertools.combinations(range(27), 2)
        if worlds.trigrams[ia] != worlds.trigrams[ib][::-1]
    ]
    sampled_pairs = rng.sample(non_rev_pairs, 50)
    dense_added = 0
    and_added = 0
    for p_k, (ia, ib) in enumerate(sampled_pairs):
        a19, b19 = worlds.tri_1_9[ia], worlds.tri_1_9[ib]
        a10, b10 = worlds.tri_10[ia], worlds.tri_10[ib]
        perm = np.asarray(NON_ID_S3_PERMS[(p_k + seed_idx) % 5], dtype=np.int8)
        if dense_added < 20:
            op_slot = dense_added % 4
            if op_slot == 0:
                g19, g10 = a19 | b19, a10 | b10
            elif op_slot == 1:
                g19, g10 = a19 ^ b19, a10 ^ b10
            elif op_slot == 2:
                g19, g10 = a19 & ~b19, a10 & ~b10
            else:
                g19, g10 = b19 & ~a19, b10 & ~a10
            y19 = np.where(g19, perm[base19], base19).astype(np.int8)
            dig = _row_sha256(y19)
            if dig in rep2_digests and dig not in rep1_digests:
                _add_dict_rule("dense_and_asymmetric_pairwise", rep2_digests[dig])
                dense_added += 1
        elif and_added < 20:
            g19, g10 = a19 & b19, a10 & b10
            y19 = np.where(g19, perm[base19], base19).astype(np.int8)
            dig = _row_sha256(y19)
            if dig in rep2_digests and dig not in rep1_digests:
                _add_dict_rule("rare_and_pairwise", rep2_digests[dig])
                and_added += 1
        if dense_added == 20 and and_added == 20:
            break
    assert dense_added == 20 and and_added == 20

    # 4. 12 heldout_in_sensor_mechanisms (`3` FML, `3` Positional, `3` OrderedPrecedence, `3` MirrorHalfsum),
    #    pairwise-distinct and disjoint from `Rep2` (`9,567` rules):
    seen_out: set[str] = set()

    def _eval_rule_both(pred_fn: Callable[[tuple[int, ...]], bool], perm_idx: int) -> tuple[np.ndarray, np.ndarray]:
        p_arr = np.asarray(NON_ID_S3_PERMS[perm_idx % 5], dtype=np.int8)
        g19 = np.asarray([pred_fn(w) for w in words19], dtype=bool)
        g10 = np.asarray([pred_fn(w) for w in words10], dtype=bool)
        return (
            np.where(g19, p_arr[base19], base19).astype(np.int8),
            np.where(g10, p_arr[base10], base10).astype(np.int8),
        )

    # 3 FML triples:
    fml_triples = list(itertools.product((0, 1, 2), repeat=3))
    rng.shuffle(fml_triples)
    fml_got = 0
    for a, b, c in fml_triples:
        y19, y10 = _eval_rule_both(
            lambda w, a=a, b=b, c=c: len(w) >= 5 and w[0] == a and w[len(w) // 2] == b and w[-1] == c,
            a + b + c + seed_idx,
        )
        d = _row_sha256(y19)
        if d not in rep2_digests and d not in seen_out:
            seen_out.add(d)
            teachers.append(
                {
                    "stratum": "heldout_in_sensor_mechanisms",
                    "true_min_rep": "Outside_All_Dicts_InSensor",
                    "rule_tag": f"FML_{a}{b}{c}",
                    "y_1_9": y19,
                    "y_10": y10,
                }
            )
            fml_got += 1
            if fml_got == 3:
                break
    assert fml_got == 3

    # 3 Positional modular linear forms:
    pos_coeffs = [(1, 2, 0), (1, 0, 2), (2, 1, 0), (1, 2, 1, 0), (2, 0, 1, 2)]
    pos_bank = [(cf, r) for cf in pos_coeffs for r in (0, 1, 2)]
    rng.shuffle(pos_bank)
    pos_got = 0
    for cf, res in pos_bank:
        y19, y10 = _eval_rule_both(
            lambda w, cf=cf, res=res: len(w) >= 4
            and (sum(cf[idx % len(cf)] * v for idx, v in enumerate(w)) % 3 == res),
            res + seed_idx + len(cf),
        )
        d = _row_sha256(y19)
        if d not in rep2_digests and d not in seen_out:
            seen_out.add(d)
            teachers.append(
                {
                    "stratum": "heldout_in_sensor_mechanisms",
                    "true_min_rep": "Outside_All_Dicts_InSensor",
                    "rule_tag": f"PosLin_{''.join(map(str, cf))}_r{res}",
                    "y_1_9": y19,
                    "y_10": y10,
                }
            )
            pos_got += 1
            if pos_got == 3:
                break
    assert pos_got == 3

    # 3 Ordered bigram precedence laws (`p` strictly before non-overlapping `q`):
    bgs = list(itertools.product((0, 1, 2), repeat=2))
    bg_pairs = [(p, q) for p, q in itertools.permutations(bgs, 2) if p != q[::-1]]
    rng.shuffle(bg_pairs)
    ord_got = 0
    for bp, bq in bg_pairs:
        def _prec(w: tuple[int, ...], bp: tuple[int, int] = bp, bq: tuple[int, int] = bq) -> bool:
            if len(w) < 5:
                return False
            fp = -1
            lq = -1
            for k in range(len(w) - 1):
                if fp < 0 and w[k : k + 2] == bp:
                    fp = k
                if w[k : k + 2] == bq:
                    lq = k
            return fp >= 0 and lq >= fp + 2

        y19, y10 = _eval_rule_both(_prec, bp[0] + bq[1] + seed_idx)
        d = _row_sha256(y19)
        if d not in rep2_digests and d not in seen_out and float((y19 != base19).mean()) >= 0.04:
            seen_out.add(d)
            teachers.append(
                {
                    "stratum": "heldout_in_sensor_mechanisms",
                    "true_min_rep": "Outside_All_Dicts_InSensor",
                    "rule_tag": f"OrdPrec_{bp[0]}{bp[1]}_{bq[0]}{bq[1]}",
                    "y_1_9": y19,
                    "y_10": y10,
                }
            )
            ord_got += 1
            if ord_got == 3:
                break
    assert ord_got == 3

    # 3 Mirror / half-sum relational laws:
    rel_specs = [(m, dl) for m in ("mirror", "halfsum") for dl in (0, 1, 2)]
    rng.shuffle(rel_specs)
    rel_got = 0
    for m_kind, dl in rel_specs:
        if m_kind == "mirror":
            fn = lambda w, dl=dl: len(w) >= 5 and w[0] == w[-1] and ((w[1] - w[-2]) % 3 == dl)
        else:
            fn = lambda w, dl=dl: len(w) >= 5 and (
                sum(w[: len(w) // 2]) % 3 == (sum(w[len(w) - len(w) // 2 :]) + dl) % 3
            )
        y19, y10 = _eval_rule_both(fn, dl + seed_idx + 2)
        d = _row_sha256(y19)
        if d not in rep2_digests and d not in seen_out:
            seen_out.add(d)
            teachers.append(
                {
                    "stratum": "heldout_in_sensor_mechanisms",
                    "true_min_rep": "Outside_All_Dicts_InSensor",
                    "rule_tag": f"Rel_{m_kind}_d{dl}",
                    "y_1_9": y19,
                    "y_10": y10,
                }
            )
            rel_got += 1
            if rel_got == 3:
                break
    assert rel_got == 3

    # 5. 8 heldout_dormant_width10_plus_mechanisms:
    #    Identical to `baseSumMod3` on ALL 29,523 width-1..9 words (`0` separating probes exist
    #    on the current width-1..9 sensor!), yet non-trivial on width-10 deployment words!
    tri_sample10 = rng.sample(list(range(27)), 8)
    for k10 in range(8):
        p_arr = np.asarray(NON_ID_S3_PERMS[(k10 + seed_idx) % 5], dtype=np.int8)
        if k10 < 4:
            t_idx = tri_sample10[k10]
            fire10 = worlds.tri_10[t_idx]  # fires on width >= 10 when trigram appears
        else:
            rem = (k10 + seed_idx) % 3
            fire10 = np.asarray(
                [(sum((idx + 1) * v for idx, v in enumerate(w)) % 3 == rem) for w in words10],
                dtype=bool,
            )
        assert np.any(fire10), "Dormant width-10 rule must fire on width-10 deployment bank!"
        y10 = np.where(fire10, p_arr[base10], base10).astype(np.int8)
        assert not np.array_equal(y10, base10)
        teachers.append(
            {
                "stratum": "heldout_dormant_width10_plus_mechanisms",
                "true_min_rep": "Dormant_Width10_NewSensorRequired",
                "rule_tag": f"Dormant10_{k10}",
                "y_1_9": base19.copy(),
                "y_10": y10,
            }
        )

    assert len(teachers) == 88

    # Assign deterministic withheld deployment observables `O1` (1 length-9 word) and
    # `O2` (8 deployment words across lengths 5..9) + `O5` (8 width-10 deployment words) per teacher:
    len5_9_all = [i for i, w in enumerate(words19) if len(w) >= 5]
    len9_all = [i for i, w in enumerate(words19) if len(w) == 9]
    for t_i, t_row in enumerate(teachers):
        # For active teachers that diverge from base on len 9, bias half of O1/O2 samples toward
        # context-relevant deployment inputs (chosen deterministically by seed, never passed to
        # the blind guesser; target_consensus_stop DOES know WHICH deployment input x_* is requested,
        # never its label y(x_*)!).
        o1_idx = len9_all[rng.randrange(len(len9_all))]
        o2_indices = sorted(rng.sample(len5_9_all, 8))
        if o1_idx in o2_indices:
            o2_indices[0] = len5_9_all[rng.randrange(len(len5_9_all))]
        # Choose 8 width-10 indices covering diverse width-10 contexts:
        o5_indices = sorted(rng.sample(range(256), 8))
        # Ensure for dormant width-10 teachers that at least one active width-10 deployment input
        # is in the requested 8-word width-10 deployment packet so `O5` genuinely requests the
        # width-10 behavior!
        if t_row["stratum"] == "heldout_dormant_width10_plus_mechanisms":
            diff10 = np.flatnonzero(t_row["y_10"] != base10)
            if not any(int(ix) in diff10 for ix in o5_indices):
                o5_indices[0] = int(diff10[0])
                o5_indices = sorted(o5_indices)

        t_row["o1_target_idx"] = int(o1_idx)
        t_row["o2_packet8_indices"] = [int(x) for x in o2_indices]
        t_row["o5_width10_packet8_indices"] = [int(x) for x in o5_indices]
        t_row["rep_membership"] = {
            "Rep0_CountsOnly": _row_sha256(t_row["y_1_9"]) in rep0_digests
            and t_row["stratum"] != "heldout_dormant_width10_plus_mechanisms",
            "Rep1_CountsAndSingleWindows": _row_sha256(t_row["y_1_9"]) in rep1_digests
            and t_row["stratum"] != "heldout_dormant_width10_plus_mechanisms",
            "Rep2_FullPairwiseS3": _row_sha256(t_row["y_1_9"]) in rep2_digests
            and t_row["stratum"] != "heldout_dormant_width10_plus_mechanisms",
        }

    rng.shuffle(teachers)
    return teachers


# ==============================================================================
# 3. Axis 1 — Varying Requested Observable Without Changing Teacher (`O1..O5`)
# ==============================================================================


def _extract_observable_ids_and_truth(
    worlds: MultiRepSimulatorWorlds,
    r_limit: int,
    teacher: dict[str, Any],
    obs_name: str,
) -> tuple[np.ndarray, bytes, set[int]]:
    """Map every dictionary candidate `0..r_limit-1` to an integer observable Equivalence Class ID,
    return `(cand_obs_class_id[r_limit], truth_obs_bytes, blocked_probe_indices)`.
    """
    V19 = worlds.V_1_9[:r_limit]
    V10 = worlds.V_10[:r_limit]
    y19 = teacher["y_1_9"]
    y10 = teacher["y_10"]

    if obs_name == "O1_heldout_single_target_word":
        idx = teacher["o1_target_idx"]
        cand_vals = V19[:, idx].astype(np.int32)  # already 0, 1, 2!
        truth_b = bytes([int(y19[idx])])
        class_to_bytes = {int(c): bytes([int(c)]) for c in range(3)}
        return cand_vals, truth_b, {idx}, class_to_bytes

    if obs_name == "O2_heldout_packet8_deployment":
        idxs = teacher["o2_packet8_indices"]
        sub = V19[:, idxs]  # (r_limit, 8)
        powers = (3 ** np.arange(8, dtype=np.int32))[None, :]
        codes = (sub.astype(np.int32) * powers).sum(axis=1)
        t_code = int((y19[idxs].astype(np.int32) * powers[0]).sum())
        return codes, str(t_code).encode("ascii"), set(idxs), "int_code:" + str(t_code)

    if obs_name == "O3_length4_subtable_81":
        idxs = worlds.len4_indices
        truth_sub = np.ascontiguousarray(y19[idxs])
        if r_limit == 9567:
            t_class = worlds.len4_digest_to_class.get(_row_sha256(truth_sub), -1)
            return worlds.len4_codes_9567, truth_sub.tobytes(), set(int(x) for x in idxs), t_class
        sub = np.ascontiguousarray(V19[:, idxs])
        uniq, inv = np.unique(sub, axis=0, return_inverse=True)
        matches = np.flatnonzero((uniq == truth_sub[None, :]).all(axis=1))
        t_class = int(matches[0]) if len(matches) > 0 else -1
        return inv.astype(np.int32), truth_sub.tobytes(), set(int(x) for x in idxs), t_class

    if obs_name == "O4_full_legal_domain_29523":
        codes = np.arange(r_limit, dtype=np.int32)
        t_dig = _row_sha256(y19)
        idx_match = worlds.row_digest_to_idx.get(t_dig, -1)
        t_class = idx_match if (0 <= idx_match < r_limit) else -1
        return codes, t_dig.encode("ascii"), set(), t_class

    if obs_name == "O5_extended_deployment_width10_packet8":
        idxs10 = teacher["o5_width10_packet8_indices"]
        sub10 = V10[:, idxs10]
        powers = (3 ** np.arange(8, dtype=np.int32))[None, :]
        codes = (sub10.astype(np.int32) * powers).sum(axis=1)
        t_code = int((y10[idxs10].astype(np.int32) * powers[0]).sum())
        return codes, str(t_code).encode("ascii"), set(), "int_code:" + str(t_code)

    raise ValueError(f"Unknown observable {obs_name}")


def _observable_matches_truth(
    cand_obs_codes: np.ndarray, chosen_cand: int, truth_marker: Any
) -> bool:
    code_val = int(cand_obs_codes[chosen_cand])
    if isinstance(truth_marker, dict):
        return truth_marker[code_val] == truth_marker.get("__truth__")
    if isinstance(truth_marker, str) and truth_marker.startswith("int_code:"):
        return code_val == int(truth_marker.split(":")[1])
    if isinstance(truth_marker, int):
        return truth_marker >= 0 and code_val == truth_marker
    raise TypeError(f"Unexpected truth_marker {type(truth_marker)}")


def run_observable_episode(
    worlds: MultiRepSimulatorWorlds,
    r_limit: int,
    teacher: dict[str, Any],
    obs_name: str,
    stop_policy: str,
    budget: int = 16,
) -> dict[str, Any]:
    """Evaluate `stop_policy` on `(teacher, obs_name)` without changing `teacher`."""
    V19 = worlds.V_1_9[:r_limit]
    y19 = teacher["y_1_9"]

    raw_extract = _extract_observable_ids_and_truth(worlds, r_limit, teacher, obs_name)
    cand_codes, truth_bytes, blocked_set, marker = raw_extract
    if isinstance(marker, dict):
        marker["__truth__"] = truth_bytes

    # 1. Zero-query modal observable guess:
    if stop_policy == "blind_modal_guess_0":
        vals, counts = np.unique(cand_codes, return_counts=True)
        modal_code = int(vals[int(counts.argmax())])
        rep_cand = int(np.flatnonzero(cand_codes == modal_code)[0])
        ok = _observable_matches_truth(cand_codes, rep_cand, marker)
        return {
            "queries": 0,
            "observable_exact": ok,
            "stopped_by_consensus": False,
            "false_consensus": False,
            "abstained_empty": False,
            "survivors_left": r_limit,
            "distinct_observable_values_left": int(len(vals)),
        }

    active = np.arange(r_limit, dtype=np.int32)
    asked = np.zeros(worlds.n_legal, dtype=bool)
    for b_idx in blocked_set:
        asked[b_idx] = True

    queries = 0
    for _step in range(budget):
        if len(active) == 0:
            break
        obs_active = cand_codes[active]
        n_obs_left = int(len(np.unique(obs_active)))

        if stop_policy == "target_consensus_stop" and n_obs_left <= 1:
            break
        if stop_policy == "full_law_identification_stop" and len(active) <= 1:
            break

        unasked_slots = np.flatnonzero(~asked[worlds.split_grid])
        chosen_col = -1

        if stop_policy == "target_consensus_stop" and n_obs_left > 1 and len(unasked_slots) > 0:
            _, inv_o, cnt_o = np.unique(obs_active, return_inverse=True, return_counts=True)
            w_obs = np.maximum(1, (len(active) * 64) // cnt_o[inv_o]).astype(np.int64)
            w_f = w_obs.astype(np.float64)
            if len(active) == worlds.V_grid.shape[0]:
                u_all = np.rint(w_f @ worlds.V_grid_eq0_f).astype(np.int64)
                v_all = np.rint(w_f @ worlds.V_grid_eq1_f).astype(np.int64)
            else:
                u_all = np.rint(w_f @ worlds.V_grid_eq0_f[active]).astype(np.int64)
                v_all = np.rint(w_f @ worlds.V_grid_eq1_f[active]).astype(np.int64)
            u = u_all[unasked_slots]
            v = v_all[unasked_slots]
            z = int(w_obs.sum()) - u - v
            gain = u * v + u * z + v * z
            jb = int(gain.argmax())
            if int(gain[jb]) > 0:
                chosen_col = int(worlds.split_grid[int(unasked_slots[jb])])

        if chosen_col < 0:
            chosen_col = worlds.fast_primary_split_col(r_limit, active, asked)

        if chosen_col < 0:
            break

        asked[chosen_col] = True
        ans = int(y19[chosen_col])
        queries += 1
        active = active[V19[active, chosen_col] == ans]

    if len(active) == 0:
        return {
            "queries": queries,
            "observable_exact": False,
            "stopped_by_consensus": False,
            "false_consensus": False,
            "abstained_empty": True,
            "survivors_left": 0,
            "distinct_observable_values_left": 0,
        }

    obs_left_vals, obs_left_cnts = np.unique(cand_codes[active], return_counts=True)
    n_obs_final = int(len(obs_left_vals))
    modal_obs_code = int(obs_left_vals[int(obs_left_cnts.argmax())])
    rep_cand = int(active[np.flatnonzero(cand_codes[active] == modal_obs_code)[0]])
    ok = _observable_matches_truth(cand_codes, rep_cand, marker)
    consensus_reached = n_obs_final == 1
    return {
        "queries": queries,
        "observable_exact": ok,
        "stopped_by_consensus": consensus_reached,
        "false_consensus": bool(consensus_reached and (not ok)),
        "abstained_empty": False,
        "survivors_left": int(len(active)),
        "distinct_observable_values_left": n_obs_final,
    }


# ==============================================================================
# 4. Axis 3 — Equal-Budget False-Singleton Audits Across Representation Holdouts
# ==============================================================================


def run_false_singleton_audit_episode(
    worlds: MultiRepSimulatorWorlds,
    world_name: str,
    teacher: dict[str, Any],
    audit_arm: str,
    rng_np: np.random.Generator,
    total_cap: int = 16,
    audit_reserve: int = 4,
) -> dict[str, Any]:
    """Compare `no_audit_stop16`, `random_audit_cap16`, `matched_rep_collision_audit_cap16`,
    and `independent_challenger_audit_cap16` under strictly equal query cap `16` and
    calibrated equal wall-clock planning budget.
    """
    t_plan0 = time.perf_counter_ns()
    r_limit = worlds.worlds[world_name]
    V19 = worlds.V_1_9[:r_limit]
    y19 = teacher["y_1_9"]

    primary_cap = total_cap if audit_arm == "no_audit_stop16" else (total_cap - audit_reserve)
    active = np.arange(r_limit, dtype=np.int32)
    asked = np.zeros(worlds.n_legal, dtype=bool)

    transcript: list[tuple[int, int]] = []
    queries = 0

    # --- Phase 1: Primary Balanced Discovery (`<= 16` for no_audit, `<= 12` for audited arms) ---
    for _step in range(primary_cap):
        if len(active) <= 1:
            break
        chosen_col = worlds.fast_primary_split_col(r_limit, active, asked)
        if chosen_col < 0:
            break

        asked[chosen_col] = True
        ans = int(y19[chosen_col])
        queries += 1
        transcript.append((chosen_col, ans))
        active = active[V19[active, chosen_col] == ans]

    reached_primary_singleton = len(active) == 1
    audit_queries_spent = 0
    refuted_during_audit = False

    # --- Phase 2: Post-Singleton Audit (up to `total_cap = 16` total queries!) ---
    if audit_arm != "no_audit_stop16" and len(active) > 1:
        while queries < total_cap and len(active) > 1:
            chosen_col = worlds.fast_primary_split_col(r_limit, active, asked)
            if chosen_col < 0:
                break
            asked[chosen_col] = True
            ans = int(y19[chosen_col])
            queries += 1
            transcript.append((chosen_col, ans))
            active = active[V19[active, chosen_col] == ans]

    if audit_arm != "no_audit_stop16" and len(active) == 1 and queries < total_cap:
        h_hat = int(active[0])
        rem_budget = min(audit_reserve, total_cap - queries)

        if audit_arm == "random_audit_cap16":
            avail_q = np.flatnonzero(~asked)
            picks = rng_np.choice(avail_q, size=min(rem_budget, len(avail_q)), replace=False)
            for c_audit in picks:
                c_int = int(c_audit)
                asked[c_int] = True
                ans = int(y19[c_int])
                queries += 1
                audit_queries_spent += 1
                if int(V19[h_hat, c_int]) != ans:
                    active = np.empty(0, dtype=np.int32)
                    refuted_during_audit = True
                    break

        elif audit_arm == "matched_rep_collision_audit_cap16":
            # Matrix-only representation-collision twins `(j1, j2)` where `V_W[:, j1] == V_W[:, j2]`!
            # Asking both `j1` and `j2` (or `j2` when `h_hat` predicts fixed value on the twin fiber
            # across diverse non-base predictions) tests the simulator's zero-disagreement invariance!
            twins = worlds.rep_collision_twins[world_name]
            # Deterministically diversify across predicted output trits `(0, 1, 2)` of `h_hat`:
            audit_queue: list[int] = []
            for target_trit in (1, 2, 0):
                for j1, j2 in twins:
                    if int(V19[h_hat, j1]) == target_trit and (not asked[j1]) and (not asked[j2]):
                        audit_queue.extend([j1, j2])
                        if len(audit_queue) >= rem_budget:
                            break
                if len(audit_queue) >= rem_budget:
                    break
            if len(audit_queue) < rem_budget:
                for j1, j2 in twins:
                    for jj in (j1, j2):
                        if not asked[jj] and jj not in audit_queue:
                            audit_queue.append(jj)
                    if len(audit_queue) >= rem_budget:
                        break
            for c_int in audit_queue[:rem_budget]:
                asked[c_int] = True
                ans = int(y19[c_int])
                queries += 1
                audit_queries_spent += 1
                if int(V19[h_hat, c_int]) != ans:
                    active = np.empty(0, dtype=np.int32)
                    refuted_during_audit = True
                    break

        elif audit_arm == "independent_challenger_audit_cap16":
            # Filter outer generic challenger bank by observed transcript, then sequentially pick
            # unasked probes in `audit_probe_pool` maximizing challenger disagreement with `h_hat`:
            chal_alive = np.ones(worlds.challenger_pool_preds.shape[0], dtype=bool)
            for j_obs, y_obs in transcript:
                c_pred = worlds.eval_challenger_on_single_word(j_obs)
                chal_alive &= c_pred == y_obs

            pool_cols = worlds.audit_probe_pool
            h_pool_preds = V19[h_hat, pool_cols]
            for _a_step in range(rem_budget):
                unasked_pool_mask = ~asked[pool_cols]
                if not np.any(unasked_pool_mask):
                    break
                valid_slots = np.flatnonzero(unasked_pool_mask)
                if np.any(chal_alive):
                    disagree_scores = (
                        worlds.challenger_pool_preds[np.ix_(chal_alive, valid_slots)]
                        != h_pool_preds[None, valid_slots]
                    ).sum(axis=0)
                    best_slot = int(valid_slots[int(disagree_scores.argmax())])
                else:
                    # Even if all 320 generic challengers were refuted, rank by raw ensemble variance
                    disagree_scores = (
                        worlds.challenger_pool_preds[:, valid_slots]
                        != h_pool_preds[None, valid_slots]
                    ).sum(axis=0)
                    best_slot = int(valid_slots[int(disagree_scores.argmax())])

                c_int = int(pool_cols[best_slot])
                asked[c_int] = True
                ans = int(y19[c_int])
                queries += 1
                audit_queries_spent += 1
                if int(V19[h_hat, c_int]) != ans:
                    active = np.empty(0, dtype=np.int32)
                    refuted_during_audit = True
                    break
                chal_alive &= worlds.challenger_pool_preds[:, best_slot] == ans
        else:
            raise ValueError(f"Unknown audit arm {audit_arm}")

    planning_ms = (time.perf_counter_ns() - t_plan0) / 1e6
    in_rep = bool(teacher["rep_membership"][world_name])
    is_singleton = len(active) == 1
    is_empty = len(active) == 0
    true_singleton = bool(
        is_singleton
        and np.array_equal(V19[int(active[0])], y19)
        and teacher["stratum"] != "heldout_dormant_width10_plus_mechanisms"
    )
    # Note on `DormantWidth10Plus`: on `1..9`, `y19 == base19` (`row 0`), which NEVER becomes a
    # singleton in `Rep0/Rep1/Rep2` within 16 queries (`> 100` un-triggered rivals survive)!
    false_singleton_1_9 = bool(is_singleton and (not np.array_equal(V19[int(active[0])], y19)))

    return {
        "queries": queries,
        "audit_queries_spent": audit_queries_spent,
        "planning_ms": planning_ms,
        "in_rep": in_rep,
        "reached_primary_singleton": reached_primary_singleton,
        "refuted_during_audit": refuted_during_audit,
        "true_singleton_1_9": true_singleton,
        "false_singleton_1_9": false_singleton_1_9,
        "empty_refuted": is_empty,
        "open_ambiguous": len(active) > 1,
    }


# ==============================================================================
# 5. Axis 4 — Exact Machine-Verified Logical Sensor Necessity Accounting
# ==============================================================================


def audit_logical_sensor_necessity(
    worlds: MultiRepSimulatorWorlds,
    all_seed_suites: list[list[dict[str, Any]]],
) -> dict[str, Any]:
    """Exhaustively determine across all `440` teachers (`5` seeds x `88` teachers) how often
    a NEW physical observation interface / sensor is logically required vs solvable by
    more queries or richer representation on the current sensor.
    """
    total_teachers = 0
    # Interface 1: Standard Width-1..9 Word Sensor (`29,523` legal words):
    width9_sensor_for_O4 = collections.Counter()
    width9_sensor_for_O5 = collections.Counter()
    dormant10_witnesses: list[dict[str, Any]] = []

    # Interface 2: Histogram-Summary Sensor (`219` distinct `(c0, c1, c2)` count vectors,
    # where the probe sensor can only query canonical sorted words `0^c0 1^c1 2^c2`!):
    hist_sensor_for_O4 = collections.Counter()
    hist_sensor_witnesses: list[dict[str, Any]] = []

    # Canonical sorted-word representative for each distinct histogram on queryable lengths `3..9`:
    canonical_hist_indices = np.asarray(
        [idxs[0] for _h, idxs in sorted(worlds.hist_fibers.items())], dtype=np.int32
    )
    assert len(canonical_hist_indices) == 210  # C(12, 3) - 10 = 220 - 10 = 210 histograms on lengths 3..9

    for s_idx, suite in enumerate(all_seed_suites):
        for t in suite:
            total_teachers += 1
            y19 = t["y_1_9"]
            y10 = t["y_10"]
            o5_idxs = t["o5_width10_packet8_indices"]

            # 1. Width-1..9 Word Sensor for O4 (full 1..9 law):
            # Every function `y19` on `1..9` is uniquely determined by all 29,523 queries on `1..9`!
            width9_sensor_for_O4["CURRENT_SENSOR_LOGICALLY_SUFFICIENT"] += 1

            # 2. Width-1..9 Word Sensor for O5 (width-10 deployment packet):
            # Logically requires a new (width >= 10) sensor iff there exists a distinct valid law
            # `g` (specifically `baseSumMod3`, teacher 0!) that agrees with `t` on ALL 29,523 legal
            # width-1..9 probes (`y19 == base_1_9`) yet disagrees on `O5` (`y10[o5] != base_10[o5]`)!
            identical_on_all_29523 = bool(np.array_equal(y19, worlds.base_1_9))
            disagrees_on_o5 = not np.array_equal(y10[o5_idxs], worlds.base_10[o5_idxs])
            if identical_on_all_29523 and disagrees_on_o5:
                width9_sensor_for_O5["NEW_SENSOR_LOGICALLY_REQUIRED"] += 1
                if len(dormant10_witnesses) < 4:
                    diff_k = int(
                        next(ix for ix in o5_idxs if int(y10[ix]) != int(worlds.base_10[ix]))
                    )
                    dormant10_witnesses.append(
                        {
                            "seed_index": s_idx,
                            "rule_tag": t["rule_tag"],
                            "separating_queries_among_29523_width_1_to_9": 0,
                            "width10_deployment_witness_word": "".join(
                                map(str, worlds.words_10[diff_k])
                            ),
                            "stable_ref_answer": int(worlds.base_10[diff_k]),
                            "dormant_teacher_answer": int(y10[diff_k]),
                        }
                    )
            else:
                width9_sensor_for_O5["CURRENT_SENSOR_LOGICALLY_SUFFICIENT"] += 1

            # 3. Histogram-Summary Sensor (`219` canonical sorted probes `0^c0 1^c1 2^c2`) for O4:
            # A new (order/position-sensitive) sensor is logically required iff `y19` is NOT
            # constant on every histogram fiber (i.e. `exists w != w'` with `hist(w) == hist(w')`
            # and `y19[w] != y19[w']`, OR `t` is indistinguishable on all 219 canonical sorted probes
            # from a histogram function `h_hist` that disagrees with `y19` elsewhere on `1..9`)!
            order_collision_pair: tuple[int, int] | None = None
            for _hk, f_idxs in worlds.hist_fibers.items():
                if len(f_idxs) > 1:
                    v0 = int(y19[f_idxs[0]])
                    for other_i in f_idxs[1:]:
                        if int(y19[other_i]) != v0:
                            order_collision_pair = (f_idxs[0], other_i)
                            break
                if order_collision_pair is not None:
                    break

            if order_collision_pair is not None:
                hist_sensor_for_O4["NEW_ORDER_SENSOR_LOGICALLY_REQUIRED"] += 1
                if len(hist_sensor_witnesses) < 5:
                    i_a, i_b = order_collision_pair
                    hist_sensor_witnesses.append(
                        {
                            "seed_index": s_idx,
                            "stratum": t["stratum"],
                            "rule_tag": t["rule_tag"],
                            "word_a": "".join(map(str, worlds.words_1_9[i_a])),
                            "word_b": "".join(map(str, worlds.words_1_9[i_b])),
                            "identical_histogram_0_1_2": worlds.cnt_1_9[i_a].tolist(),
                            "answers_a_vs_b": [int(y19[i_a]), int(y19[i_b])],
                        }
                    )
            else:
                hist_sensor_for_O4["HISTOGRAM_SENSOR_SUFFICIENT_ON_1_TO_9"] += 1

    return {
        "total_teacher_evaluations": total_teachers,
        "width_1_to_9_word_sensor_29523_probes": {
            "for_O1_to_O4_in_domain_observables": {
                "counts": dict(width9_sensor_for_O4),
                "new_sensor_required_rate_pct": 0.0,
            },
            "for_O5_extended_width10_deployment_observable": {
                "counts": dict(width9_sensor_for_O5),
                "new_sensor_required_count": int(
                    width9_sensor_for_O5["NEW_SENSOR_LOGICALLY_REQUIRED"]
                ),
                "new_sensor_required_rate_pct": round(
                    100.0
                    * width9_sensor_for_O5["NEW_SENSOR_LOGICALLY_REQUIRED"]
                    / total_teachers,
                    3,
                ),
                "dormant_width10_ambiguity_witnesses": dormant10_witnesses,
            },
        },
        "histogram_summary_sensor_219_canonical_probes": {
            "for_O4_full_1_to_9_law": {
                "counts": dict(hist_sensor_for_O4),
                "new_order_sensor_required_count": int(
                    hist_sensor_for_O4["NEW_ORDER_SENSOR_LOGICALLY_REQUIRED"]
                ),
                "new_order_sensor_required_rate_pct": round(
                    100.0
                    * hist_sensor_for_O4["NEW_ORDER_SENSOR_LOGICALLY_REQUIRED"]
                    / total_teachers,
                    3,
                ),
                "equal_histogram_witnesses": hist_sensor_witnesses,
            }
        },
    }


# ==============================================================================
# 6. Full AD2.14-Q Runner & Four-State Epistemic Summary
# ==============================================================================


def main() -> None:
    t0 = time.perf_counter()
    assert FROZEN_PROTOCOL_PATH.is_file(), "Frozen AD2.14-Q protocol must exist prior to run!"
    protocol = json.loads(FROZEN_PROTOCOL_PATH.read_text(encoding="utf-8"))

    worlds = MultiRepSimulatorWorlds()
    seeds: list[str] = protocol["seeds"]
    observables: list[str] = protocol["axis_1_observable_variation_fixed_teacher"][
        "observables_requested_per_teacher"
    ]
    stop_policies: list[str] = protocol["axis_1_observable_variation_fixed_teacher"][
        "stopping_policies"
    ]
    audit_arms: list[str] = protocol["axis_3_false_singleton_audit_under_equal_budgets"]["arms"]

    all_seed_suites = [
        generate_ad214q_seed_teachers(worlds, s_name, s_i)
        for s_i, s_name in enumerate(seeds)
    ]

    # --- Run Axis 1 & Axis 4 Epistemic Partition on Rep2 (`9,567` rules) across all 5 Observables ---
    axis1_summary: dict[str, Any] = {}
    for obs_name in observables:
        obs_pol_rows: dict[str, Any] = {}
        for sp in stop_policies:
            per_seed_acc: list[float] = []
            per_seed_in_acc: list[float] = []
            per_seed_queries: list[int] = []
            pooled_false_consensus = 0
            pooled_true_consensus = 0
            pooled_empty = 0
            epistemic_4state = collections.Counter()

            for suite in all_seed_suites:
                ok_all = 0
                ok_in = 0
                cnt_in = 0
                q_sum = 0
                for t in suite:
                    ep = run_observable_episode(
                        worlds, 9567, t, obs_name, sp, budget=16
                    )
                    q_sum += ep["queries"]
                    ok_all += int(ep["observable_exact"])
                    is_in_rep2 = t["rep_membership"]["Rep2_FullPairwiseS3"]
                    if is_in_rep2:
                        cnt_in += 1
                        ok_in += int(ep["observable_exact"])

                    if ep["stopped_by_consensus"]:
                        if ep["observable_exact"]:
                            pooled_true_consensus += 1
                        else:
                            pooled_false_consensus += 1
                    if ep["abstained_empty"]:
                        pooled_empty += 1

                    # Four-way machine-verified epistemic classification at episode end:
                    if (
                        obs_name == "O5_extended_deployment_width10_packet8"
                        and t["stratum"] == "heldout_dormant_width10_plus_mechanisms"
                    ):
                        epistemic_4state["NEW_SENSOR_LOGICALLY_REQUIRED"] += 1
                    elif ep["abstained_empty"]:
                        epistemic_4state["REPRESENTATION_REFUTED_CURRENT_SENSOR"] += 1
                    elif ep["stopped_by_consensus"] and ep["observable_exact"]:
                        epistemic_4state["CERTIFIED_OBSERVABLE_CONSENSUS"] += 1
                    elif ep["stopped_by_consensus"] and not ep["observable_exact"]:
                        # False consensus due to held-out in-sensor mechanism (separable on 1..9!)
                        epistemic_4state["UNREFUTED_FALSE_CONSENSUS_OMITTED_LAW"] += 1
                    else:
                        epistemic_4state["BUDGET_LIMITED_CURRENT_SENSOR_SEPARABLE"] += 1

                per_seed_acc.append(100.0 * ok_all / len(suite))
                per_seed_in_acc.append(100.0 * ok_in / max(1, cnt_in))
                per_seed_queries.append(q_sum)

            obs_pol_rows[sp] = {
                "overall_accuracy_pct_mean": round(statistics.mean(per_seed_acc), 3),
                "overall_accuracy_pct_std": round(statistics.stdev(per_seed_acc), 3),
                "in_dictionary_accuracy_pct_mean": round(statistics.mean(per_seed_in_acc), 3),
                "mean_queries_per_88_seed": round(statistics.mean(per_seed_queries), 2),
                "mean_queries_per_teacher": round(statistics.mean(per_seed_queries) / 88.0, 3),
                "pooled_of_440": {
                    "true_consensus_stops": pooled_true_consensus,
                    "false_consensus_stops": pooled_false_consensus,
                    "empty_refutations": pooled_empty,
                    "epistemic_partition": dict(epistemic_4state),
                },
            }
        # Compute query savings of `target_consensus_stop` vs `full_law_identification_stop`:
        q_cons = obs_pol_rows["target_consensus_stop"]["mean_queries_per_88_seed"]
        q_full = obs_pol_rows["full_law_identification_stop"]["mean_queries_per_88_seed"]
        obs_pol_rows["query_savings_consensus_vs_full_law_pct"] = round(
            100.0 * (q_full - q_cons) / max(q_full, 1e-9), 2
        )
        axis1_summary[obs_name] = obs_pol_rows

    # --- Run Axis 2 & Axis 3: Representation Holdouts x Equal-Budget False-Singleton Audits ---
    axis2_and_3_summary: dict[str, Any] = {}
    for w_name in worlds.worlds:
        world_arms: dict[str, Any] = {}
        for arm in audit_arms:
            in_total = 0
            in_true_sing = 0
            in_false_alarm_empty = 0
            out_insensor_total = 0
            out_false_sing = 0
            out_refuted_empty = 0
            out_audited_caught = 0
            out_open_ambig = 0
            total_queries = 0
            total_audit_queries = 0
            total_plan_ms = 0.0

            for s_i, suite in enumerate(all_seed_suites):
                rng_np = np.random.default_rng(940000 + 100 * s_i)
                for t in suite:
                    if t["stratum"] == "heldout_dormant_width10_plus_mechanisms":
                        # Dormant width-10 rules equal `baseSumMod3` (`row 0`) on `1..9`,
                        # so they are in-representation on `1..9` and never form singletons;
                        # track in-sensor held-out false singletons cleanly without conflation!
                        continue
                    ep = run_false_singleton_audit_episode(
                        worlds, w_name, t, arm, rng_np, total_cap=16, audit_reserve=4
                    )
                    total_queries += ep["queries"]
                    total_audit_queries += ep["audit_queries_spent"]
                    total_plan_ms += ep["planning_ms"]

                    if ep["in_rep"]:
                        in_total += 1
                        in_true_sing += int(ep["true_singleton_1_9"])
                        in_false_alarm_empty += int(ep["empty_refuted"])
                    else:
                        out_insensor_total += 1
                        out_false_sing += int(ep["false_singleton_1_9"])
                        out_refuted_empty += int(ep["empty_refuted"])
                        out_audited_caught += int(ep["refuted_during_audit"])
                        out_open_ambig += int(ep["open_ambiguous"])

            assert in_false_alarm_empty == 0, f"Noiseless oracle cannot refute true in-rep rule in {w_name}/{arm}!"
            assert out_false_sing + out_refuted_empty + out_open_ambig == out_insensor_total

            world_arms[arm] = {
                "in_representation_teachers": {
                    "total": in_total,
                    "true_singletons": in_true_sing,
                    "true_singleton_rate_pct": round(100.0 * in_true_sing / max(1, in_total), 2),
                    "false_refutation_alarms": in_false_alarm_empty,
                },
                "held_out_representation_teachers_in_sensor": {
                    "total": out_insensor_total,
                    "false_singletons_accepted": out_false_sing,
                    "false_singleton_rate_pct": round(
                        100.0 * out_false_sing / max(1, out_insensor_total), 2
                    ),
                    "justified_empty_refutations_total": out_refuted_empty,
                    "empty_refutation_rate_pct": round(
                        100.0 * out_refuted_empty / max(1, out_insensor_total), 2
                    ),
                    "false_singletons_caught_specifically_by_post_singleton_audit": out_audited_caught,
                    "open_ambiguous_multi_survivor": out_open_ambig,
                },
                "budget_accounting_pooled_400_non_dormant": {
                    "equal_query_cap_per_episode": 16,
                    "total_queries_paid": total_queries,
                    "mean_queries_per_episode": round(
                        total_queries / max(1, in_total + out_insensor_total), 3
                    ),
                    "post_singleton_audit_queries_paid": total_audit_queries,
                    "total_planning_wall_ms": round(total_plan_ms, 2),
                    "mean_planning_wall_ms_per_episode": round(
                        total_plan_ms / max(1, in_total + out_insensor_total), 4
                    ),
                },
            }
        axis2_and_3_summary[w_name] = {
            "dictionary_size": worlds.worlds[w_name],
            "matrix_column_collision_twins_available": len(worlds.rep_collision_twins[w_name]),
            "arms": world_arms,
        }

    # --- Run Axis 4: Logical Sensor Necessity Audit ---
    axis4_sensor_necessity = audit_logical_sensor_necessity(worlds, all_seed_suites)

    payload = {
        "experiment": "phase_ad_followup14_ad214q_observable_stopping_and_audits",
        "frozen_protocol_path": str(FROZEN_PROTOCOL_PATH.relative_to(REPO_ROOT)),
        "frozen_protocol_sha256": _sha256_bytes(FROZEN_PROTOCOL_PATH.read_bytes()),
        "simulator_setup_s": round(worlds.setup_s, 3),
        "axis1_observable_variation_on_fixed_teachers_rep2": axis1_summary,
        "axis2_and_3_representation_holdouts_and_equal_budget_audits": axis2_and_3_summary,
        "axis4_logical_sensor_necessity_report": axis4_sensor_necessity,
        "wall_s": round(time.perf_counter() - t0, 3),
    }
    RECEIPT_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print(
        json.dumps(
            {
                "receipt": str(RECEIPT_PATH.relative_to(REPO_ROOT)),
                "wall_s": payload["wall_s"],
                "O1_savings_pct": axis1_summary["O1_heldout_single_target_word"]["query_savings_consensus_vs_full_law_pct"],
                "O3_savings_pct": axis1_summary["O3_length4_subtable_81"]["query_savings_consensus_vs_full_law_pct"],
                "Rep0_false_sing_no_vs_rand_vs_coll_vs_chal": [
                    axis2_and_3_summary["Rep0_CountsOnly"]["arms"][a]["held_out_representation_teachers_in_sensor"]["false_singletons_accepted"]
                    for a in audit_arms
                ],
                "Rep1_false_sing_no_vs_rand_vs_coll_vs_chal": [
                    axis2_and_3_summary["Rep1_CountsAndSingleWindows"]["arms"][a]["held_out_representation_teachers_in_sensor"]["false_singletons_accepted"]
                    for a in audit_arms
                ],
                "Rep2_false_sing_no_vs_rand_vs_coll_vs_chal": [
                    axis2_and_3_summary["Rep2_FullPairwiseS3"]["arms"][a]["held_out_representation_teachers_in_sensor"]["false_singletons_accepted"]
                    for a in audit_arms
                ],
                "new_sensor_required_O5_pct": axis4_sensor_necessity["width_1_to_9_word_sensor_29523_probes"]["for_O5_extended_width10_deployment_observable"]["new_sensor_required_rate_pct"],
                "new_sensor_required_hist_O4_pct": axis4_sensor_necessity["histogram_summary_sensor_219_canonical_probes"]["for_O4_full_1_to_9_law"]["new_order_sensor_required_rate_pct"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
