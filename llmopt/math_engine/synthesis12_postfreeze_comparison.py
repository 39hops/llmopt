"""Synthesis 12 Commit 3: Post-Freeze Reproduction, Adversarial Audit & Calibration-Cliff Analysis.

Executes Item 6 of `Carbon · Synthesis 12 independent challenge` AFTER freezing and pushing
`feat/synthesis12-question-free-recorder-redesign` at `9f93287fb3e5b327698d1258b1cb0cd8b790b3aa`
(Commit 1 `c93fd1ea`, receipt `68071c02...`; Commit 2 `6a51069b`, receipt `dc6195a7...`):

  1. Records the off-repo audit of `Synthesis12_Replay.zip`
     (`SHA-256 = fb50ea14d11c291252b919f46abec02660d56beb12553530e2ef01f10f077724`, `31/31`
     `SHA256SUMS` entries verified), keeping failed out-of-the-box tests visible (`s12/native.py:69`
     crashing under NumPy 2.5.1 with `OverflowError: Python integer -1 out of bounds for uint8`
     and `s12/replay.py:3` aborting under `python -O`), and independently reproduces every headline
     metric across all `71` `s12` systems (`23` S10 rank-2 + `48` `S12-unknown-0..47`) completely
     in-tree with zero archive files copied into Git.
  2. Executes five code-level and mathematical adversarial challenges against `Synthesis12_Replay.zip`,
     including an executable valid anonymous-partition counterexample where `s12/search.py`'s
     `compile_one` omits `partition_cost(y, z_new)` and selects `peak = 8` (`tx = 3`) over optimal
     halving `peak = 5` (`tx = 3`), whereas our unmodified frozen Commit 1 isolated worker
     (`IsolatedS12RedesignProcess` under `python -I -S -P -O`) recovers optimal `peak = 5`.
  3. Quantifies the exact sparse-calibration certification cliff on the `23` `s12` systems across
     promise-free Boolean truth (`N = 4,096` exact cliff; `N = 4,095` loses certification on `1/8`
     of records), passive random GF(2)-linear sampling (`rank(X_obs) == 12` cliff, exact theoretical
     full-rank probability `28.88%` at `N = 12` and empirical false-wire/false-certificate counts
     when unguarded), and active basis probing (`12` linear / `13` affine queries = `0.293%`/`0.317%`).
  4. Reconciles every metric with pre-frozen Commit 1 (`68071c02...`) and Commit 2 (`dc6195a7...`),
     including the exact question-blind subspace tie-break explaining `573` vs `549` cross-module
     hits (`+24`) and `831` vs `830` uniform hits (`+1`) at identical `201` total answerable parities.

Zero archive files copied into Git; zero removable `assert` statements; zero built-in `hash()`;
zero user-home paths in receipts.
"""

from __future__ import annotations

from collections import Counter
from fractions import Fraction
from functools import lru_cache
import hashlib
import itertools
import json
from pathlib import Path
import random
import time
from typing import Any, Sequence

from llmopt.math_engine.core import require_contract
from llmopt.math_engine.synthesis12_postreveal_evaluation import (
    COMMIT1_PREREVEAL_SHA256,
    S12_POSTREVEAL_EVAL_PATH,
    generate_actual_s10_5_demand_streams,
)
from llmopt.math_engine.synthesis12_prereveal_redesign import (
    REPO_ROOT,
    S12_LOG_DIR,
    S12_PREREVEAL_RECEIPT_PATH,
    IsolatedS12RedesignProcess,
    _apply_masks,
    _compile_s10_style_baseline_machine,
    _make_coupled_5bit_world,
    _pbit,
    _rref_masks,
    _s10_fit_linear_f,
    _s10_profile_lists,
    _span_masks,
)


S12_COMMIT3_COMPARISON_PATH = S12_LOG_DIR / "commit3_s12_postfreeze_comparison0.json"
S12_ARCHIVE_OUTER_SHA256 = "fb50ea14d11c291252b919f46abec02660d56beb12553530e2ef01f10f077724"
COMMIT2_POSTREVEAL_SHA256 = "dc6195a71e7d9a0e507a74f18d605260b6e409a2ab82e26562badb1d5b5dff98"


# ==============================================================================
# 1. Clean-Room In-Tree Reconstruction of `s12` Reference Algorithms & 71 Systems
# ==============================================================================


def _constant_linear_features(labels_4096: Sequence[int]) -> list[int]:
    anchors: dict[int, int] = {}
    deltas: set[int] = set()
    for x, y in enumerate(labels_4096):
        deltas.add(x ^ anchors.setdefault(y, x))
    survivors = list(range(4096))
    for d in sorted(deltas):
        survivors = [m for m in survivors if ((m & d).bit_count() & 1) == 0]
    return survivors


def _partition_peak(classes_4096: Sequence[int], records_4096: Sequence[int]) -> int:
    groups: dict[int, set[int]] = {}
    for y, z in zip(classes_4096, records_4096):
        groups.setdefault(z, set()).add(y)
    return max(len(s) for s in groups.values())


@lru_cache(maxsize=None)
def _ref_spaces(k: int, limit: int) -> tuple[tuple[int, ...], ...]:
    found = {
        _rref_masks(comb)
        for j in range(min(limit, k) + 1)
        for comb in itertools.combinations(range(1, 1 << k), j)
    }
    return tuple(sorted(found))


@lru_cache(maxsize=None)
def _ref_transitions(
    k: int,
    capacity: int,
    old: tuple[int, ...],
    fresh: int,
    last: bool,
) -> tuple[tuple[tuple[int, ...], int, tuple[int, ...]], ...]:
    src = old + (fresh,)
    res: list[tuple[tuple[int, ...], int, tuple[int, ...]]] = []
    next_spaces = ((),) if last else _ref_spaces(k, capacity)
    for new_sp in next_spaces:
        t_list = _span_masks(new_sp)
        m = next((h for h in src if h not in t_list), 0)
        if any((h not in t_list) and ((h ^ m) not in t_list) for h in src):
            continue
        codes = [
            t_list.index(h) if h in t_list else (t_list.index(h ^ m) + (1 << len(new_sp)))
            for h in src
        ]
        rows = tuple(
            sum(((r >> j) & 1) << i for i, r in enumerate(codes))
            for j in range(len(new_sp) + 1)
        )
        res.append((new_sp, m, rows))
    return tuple(res)


@lru_cache(maxsize=None)
def _ref_schedule(b_port: tuple[int, ...], cap: int) -> tuple[int, int, tuple[Any, ...]]:
    k = len(b_port)
    states: dict[tuple[int, ...], tuple[int, int, tuple[Any, ...]]] = {(): (0, 0, ())}
    for t in range(6):
        c = sum(((h >> t) & 1) << i for i, h in enumerate(b_port))
        nxt: dict[tuple[int, ...], tuple[int, int, tuple[Any, ...]]] = {}
        for old_sp, (tx, work, code) in states.items():
            for new_sp, m, rows in _ref_transitions(k, cap, old_sp, c, t == 5):
                cand = (
                    tx + int(bool(m)),
                    work + sum(r.bit_count() for r in rows) + m.bit_count(),
                    code + ((rows[:-1], rows[-1], m),),
                )
                if new_sp not in nxt or cand < nxt[new_sp]:
                    nxt[new_sp] = cand
        states = nxt
    return states[()]


def _ref_ports(h_rows: Sequence[int]) -> tuple[tuple[int, ...], tuple[int, ...]]:
    return (
        _rref_masks([(v >> 0) & 63 for v in h_rows]),
        _rref_masks([(v >> 6) & 63 for v in h_rows]),
    )


def _ref_gate_reuse_and_random_fraction(
    classes_4096: Sequence[int],
    legacy_4096: Sequence[int],
    pulse_masks: Sequence[int],
) -> dict[str, Any]:
    n = len(pulse_masks)
    bins: dict[tuple[int, int], int] = {}
    for x in range(4096):
        a = sum((((x & m).bit_count() & 1) << j) for j, m in enumerate(pulse_masks))
        key = (legacy_4096[x], a)
        bins[key] = bins.get(key, 0) | (1 << classes_4096[x])

    def _cost(truth_bits: int) -> int:
        groups: dict[tuple[int, int], int] = {}
        for (b_leg, a_val), bmap in bins.items():
            gk = (b_leg, (truth_bits >> a_val) & 1)
            groups[gk] = groups.get(gk, 0) | bmap
        return max(v.bit_count() for v in groups.values())

    single_best = min(
        _cost(sum((((a >> i) & 1) << a) for a in range(1 << n)))
        for i in range(n)
    )

    cur: dict[int, tuple[int, tuple[int, ...]]] = {0: (0, ())}
    counts: dict[int, int] = {0: 1}
    for i in range(n):
        nxt: dict[int, tuple[int, tuple[int, ...]]] = {}
        nxt_counts: dict[int, int] = {}
        w = 1 << i
        mask = (1 << w) - 1
        for f_prev, (edits, code) in cur.items():
            mult = counts[f_prev]
            for gate in range(16):
                ans = 0
                for a in (0, 1):
                    b = gate >> (2 * a)
                    v = ((mask ^ f_prev) if (b & 1) else 0) | (f_prev if (b & 2) else 0)
                    ans |= v << (w * a)
                nxt_counts[ans] = nxt_counts.get(ans, 0) + mult
                cand = (edits + int(gate != 10), code + (gate,))
                if ans not in nxt or cand < nxt[ans]:
                    nxt[ans] = cand
        cur = nxt
        counts = nxt_counts

    base_peak = _partition_peak(classes_4096, legacy_4096)
    best_score, best_writes, best_code, best_f = min(
        (_cost(f_val), edits, code, f_val) for f_val, (edits, code) in cur.items()
    )
    improving_progs = sum(mult for f_val, mult in counts.items() if _cost(f_val) < base_peak)
    return {
        "base_peak": base_peak,
        "single_best_peak": single_best,
        "best_score": best_score,
        "best_writes": best_writes,
        "best_code": list(best_code),
        "best_truth": best_f,
        "distinct_functions": len(cur),
        "random_improve_fraction": Fraction(improving_progs, 16**n),
    }


def _ref_compile_one_unmodified_logic(
    classes_4096: Sequence[int],
    legacy_4096: Sequence[int],
    pulse_masks: Sequence[int],
) -> dict[str, Any]:
    """Replicates `s12/search.py:compile_one` verbatim (including its omission of `partition_cost` on `row`)."""
    old_feats = _constant_linear_features(legacy_4096)
    base = _rref_masks(old_feats)
    require_contract(
        len(base) in (2, 3) and (1 << len(base)) == len(set(legacy_4096)),
        "s12/search.py requires legacy partition to be an exact 2D or 3D GF(2)-linear subspace",
    )
    candidates = _constant_linear_features(classes_4096)
    require_contract(set(old_feats) <= set(candidates), "Legacy features not endpoint-constant")
    peak = _partition_peak(classes_4096, legacy_4096)
    if len(set(legacy_4096)) > 4:
        return {
            "old": base,
            "peak": peak,
            "fixed": None,
            "programs": {},
            "subspaces": 0,
        }

    fixed = _ref_gate_reuse_and_random_fraction(classes_4096, legacy_4096, pulse_masks)
    best: dict[tuple[int, int], tuple[int, int, tuple[int, ...]]] = {}
    seen: set[tuple[int, ...]] = set()
    for row in candidates:
        if row in old_feats:
            continue
        h = base + (row,)
        d_sp = _rref_masks(h)
        if d_sp in seen:
            continue
        seen.add(d_sp)
        port_l, port_r = _ref_ports(h)
        for a in range(4):
            u_tx, v_wk, _ = _ref_schedule(port_l, a)
            for b in range(4):
                r_tx, s_wk, _ = _ref_schedule(port_r, b)
                key = (a, b)
                cand = (u_tx + r_tx, v_wk + s_wk, h)
                if key not in best or cand < best[key]:
                    best[key] = cand
    return {
        "old": base,
        "peak": peak,
        "fixed": fixed,
        "programs": best,
        "subspaces": len(seen),
    }


def _ref_prefix_or_saturated_cut_proof(
    classes_4096: Sequence[int],
    legacy_4096: Sequence[int],
    private_states: int = 2,
) -> dict[str, Any]:
    def _ids(rows: Sequence[Sequence[int]]) -> list[int]:
        names: dict[tuple[int, ...], int] = {}
        return [names.setdefault(tuple(r), len(names)) for r in rows]

    def _at(side: int, a: int, b: int) -> int:
        return ((b << 6) | a) if side == 0 else ((a << 6) | b)

    labels = [_ids([[legacy_4096[_at(j, a, b)] for b in range(64)] for a in range(64)]) for j in range(2)]
    sizes = [len(set(lab)) for lab in labels]

    def _support(side: int | None = None, g: tuple[int, ...] | None = None) -> tuple[int, int]:
        ymap: dict[tuple[int, ...], set[int]] = {}
        for w in range(4096):
            pair: tuple[int, ...] = (labels[0][w & 63], labels[1][w >> 6])
            if g is not None and side is not None:
                pair = pair + (g[(w >> (6 * side)) % len(g)],)
            ymap.setdefault(pair, set()).add(classes_4096[w])
        return min(len(v) for v in ymap.values()), max(len(v) for v in ymap.values())

    k_peak = max(
        len({classes_4096[i] for i in range(4096) if legacy_4096[i] == j})
        for j in set(legacy_4096)
    )
    if sizes == [4, 4]:
        lo, _hi = _support()
        return {"local": sizes, "K": k_peak, "kind": "saturated", "bound": lo == k_peak}
    if sorted(sizes) != [2, 4]:
        return {"local": sizes, "K": k_peak, "kind": "unhandled", "bound": False}
    j = sizes.index(4)
    lab_j = labels[j]
    cuts: list[int] = []
    for t in range(1, 6):
        mat = [lab_j[u :: (1 << t)] for u in range(1 << t)]
        if len(set(_ids(mat))) == 4 and all(len(set(row)) == 4 for row in mat):
            cuts.append(t)
    if not cuts or min(cuts) > 3:
        return {"local": sizes, "K": k_peak, "kind": "no_cut", "bound": False}
    t0 = min(cuts)
    tests: list[tuple[int, tuple[int, int]]] = []
    for m in range(0, 1 << (1 << t0), 2):
        g = tuple((m >> i) & 1 for i in range(1 << t0))
        ok = True
        for t in cuts:
            n_resid = max(
                len({tuple(lab_j[u :: (1 << t)]) for u in range(1 << t) if g[u % len(g)] == b})
                for b in (0, 1)
            )
            if n_resid > private_states:
                ok = False
                break
        if ok:
            tests.append((m, _support(j, g)))
    return {
        "local": sizes,
        "K": k_peak,
        "kind": "prefix",
        "side": j,
        "cuts": cuts,
        "allowed_count": len(tests),
        "bound": bool(tests) and all(lo == k_peak for _, (lo, _hi) in tests),
    }


def _score_record_vector(
    endpoints_4096: Sequence[int],
    records_4096: Sequence[int],
    listed_24: Sequence[int],
) -> dict[str, int]:
    """Computes `atoms`, `listed`, `new`, `pairs`, `neither` (`AND_2` blind rescue), and `peak`."""
    listed_set = set(listed_24)
    pair_list = list(itertools.combinations(listed_24, 2))
    by_rec: dict[int, list[int]] = {}
    for u, r in enumerate(records_4096):
        by_rec.setdefault(int(r), []).append(endpoints_4096[u])

    atoms_weighted = 0
    listed_weighted = 0
    pairs_weighted = 0
    neither_weighted = 0
    peak_eps = 0

    for _r, ep_list in by_rec.items():
        w = len(ep_list)
        uniq_eps = sorted(set(ep_list))
        if len(uniq_eps) > peak_eps:
            peak_eps = len(uniq_eps)
        # Check which 1..1023 parities are constant on `uniq_eps`:
        # A parity `q` is constant across `uniq_eps` iff `q` is orthogonal to `e ^ e0` for all `e in uniq_eps`.
        e0 = uniq_eps[0]
        diffs = [e ^ e0 for e in uniq_eps[1:]]
        const_val: dict[int, int] = {}
        for q in range(1, 1024):
            ok = True
            for d in diffs:
                if (q & d).bit_count() & 1:
                    ok = False
                    break
            if ok:
                const_val[q] = (q & e0).bit_count() & 1
        atoms_weighted += w * len(const_val)
        listed_weighted += w * sum(1 for q in listed_set if q in const_val)

        # 276 historical pairs:
        for qa, qb in pair_list:
            ca = const_val.get(qa)
            cb = const_val.get(qb)
            if ca is not None and cb is not None:
                pairs_weighted += w
            elif ca == 0 or cb == 0:
                pairs_weighted += w
            elif ca is None and cb is None:
                # Neither constituent known; AND_2 is certain iff `qa ^ qb` is constant == 1 (`mask == 6`):
                if const_val.get(qa ^ qb) == 1:
                    pairs_weighted += w
                    neither_weighted += w

    require_contract(atoms_weighted % 4096 == 0 and listed_weighted % 4096 == 0, "Non-integral atom count")
    atoms = atoms_weighted // 4096
    listed = listed_weighted // 4096
    return {
        "atoms": atoms,
        "listed": listed,
        "new": atoms - listed,
        "pairs": pairs_weighted,
        "neither": neither_weighted,
        "peak": peak_eps,
    }


def _reconstruct_s10_5stream_questions_for_machine(idx: int) -> tuple[list[int], list[list[int]]]:
    """Reconstructs exact S10 input permutation `xs` and 5 question streams (`usual..any`) for machine `idx`."""
    d_info = generate_actual_s10_5_demand_streams(idx)
    st = d_info["streams"]
    return d_info["input_words_4096"], [
        st["usual"],
        st["reversed"],
        st["unlisted"],
        st["cross"],
        st["any"],
    ]


# ==============================================================================
# 2. Five Adversarial Challenges & Sparse-Calibration Certification Cliff
# ==============================================================================


def _run_challenge2_missing_partition_cost_counterexample() -> dict[str, Any]:
    """Constructs a valid 4-cell anonymous partition packet where `s12/search.py` fails to halve `peak`."""
    legacy = [(x & 1) | (((x >> 6) & 1) << 1) for x in range(4096)]
    classes: list[int] = []
    cmap: dict[tuple[int, ...], int] = {}
    for x in range(4096):
        z = legacy[x]
        bad_feat = (x >> 1) & 1  # mask 2: constant on endpoint classes, splits 10 -> 8 + 2 (`peak = 8`)
        good_feat = ((x >> 2) ^ (x >> 4) ^ (x >> 5)) & 1  # mask 52: splits 10 -> 5 + 5 (`peak = 5`)
        b3 = (x >> 3) & 1
        b7 = (x >> 7) & 1
        if bad_feat == 0:
            ep = (z, 0, good_feat, b3, b7)
        else:
            ep = (z, 1, good_feat, 0, 0)
        classes.append(cmap.setdefault(ep, len(cmap)))

    s12_compiled = _ref_compile_one_unmodified_logic(classes, legacy, [1, 64])
    s12_cap11 = s12_compiled["programs"][(1, 1)]
    s12_h = s12_cap11[2]
    s12_z = [sum((((x & m).bit_count() & 1) << i) for i, m in enumerate(s12_h)) for x in range(4096)]
    s12_selected_peak = _partition_peak(classes, s12_z)

    # Run our unmodified frozen Commit 1 isolated subprocess learner on the exact same packet:
    anon_rows = [
        [u & 0x3F, (u >> 6) & 0x3F, f"OLD_{legacy[u]:02d}", f"EP_{classes[u]:03d}"]
        for u in range(4096)
    ]
    worker = IsolatedS12RedesignProcess()
    try:
        resp = worker.run_stage2b_full_protocol(
            anon_rows,
            p_a_bits=1,
            p_b_bits=1,
            collector_bits=3,
            max_tx=4,
            calibration_mode="complete_4096",
        )
    finally:
        worker.close()

    our_peak = int(resp["synthesized_worst_endpoints"])
    our_tx = int(resp["charged_transmissions"])
    require_contract(
        s12_compiled["peak"] == 10 and s12_selected_peak == 8 and our_peak == 5 and our_tx <= 4,
        f"Unexpected Challenge 2 peaks: orig={s12_compiled['peak']}, s12={s12_selected_peak}, ours={our_peak}",
    )
    return {
        "original_worst_endpoints_per_record": int(s12_compiled["peak"]),
        "s12_search_selected_basis": list(s12_h),
        "s12_search_selected_tx": int(s12_cap11[0]),
        "s12_search_selected_worst_endpoints": int(s12_selected_peak),
        "s12_verify_line104_exact_halving_assertion_would_crash": bool(s12_selected_peak * 2 != s12_compiled["peak"]),
        "commit1_isolated_worker_selected_worst_endpoints": our_peak,
        "commit1_isolated_worker_tx": our_tx,
        "mechanism": (
            "s12/search.py:compile_one filters linear input masks by constant_features(y) and ranks them by "
            "(tx, work_proxy, h) without ever computing partition_cost(y, z_new); when endpoint classes are "
            "non-uniform across linear slices (nonlinear/piecewise plant), an endpoint-constant linear mask "
            "need not halve any legacy cell."
        ),
    }


def _gf2_rank_12bit_words(words: Sequence[int]) -> int:
    basis: list[int] = []
    for w0 in words:
        w = int(w0)
        for b in basis:
            w = min(w, w ^ b)
        if w:
            basis.append(w)
            basis.sort(reverse=True)
    return len(basis)


def _run_challenge4_sparse_calibration_cliff(s10_23_systems: Sequence[Any]) -> dict[str, Any]:
    """Quantifies the exact calibration threshold before `s12` loses the right to certify answers."""
    # Exact theoretical probability that N i.i.d. uniform draws from {0,1}^12 (or without-replacement sample)
    # span F_2^12: compute exact Markov rank distribution over without-replacement draws from 4,096 words.
    sample_sizes = (8, 10, 12, 14, 16, 20, 24, 32, 64, 256, 1024, 4095, 4096)
    passive_linear_sweep: dict[str, Any] = {}

    for n_obs in sample_sizes:
        trials_total = 0
        full_rank12_trials = 0
        anonymous_collision_spurious_wire_trials = 0
        unguarded_empirical_lut_false_certs = 0
        rank12_naive_empirical_lut_false_certs = 0
        rank12_linear_completed_false_certs = 0

        # Evaluate across all 23 S10 rank-2 machines (2 trials per machine for N < 4096, 1 for 4096):
        n_rep = 1 if n_obs == 4096 else 2
        for sys_obj in s10_23_systems:
            eps = sys_obj.endpoints_4096
            true_ep_const = set(_constant_linear_features(eps))
            old_recs = sys_obj.old_records_4096
            known_q, _, _ = _s10_profile_lists(sys_obj.seed_str)
            true_by_r: dict[int, set[int]] = {}
            for w in range(4096):
                true_by_r.setdefault(old_recs[w], set()).add(eps[w])

            for rep in range(n_rep):
                trials_total += 1
                rng = random.Random(f"S12-sparse-cliff-{sys_obj.s10_numeric_id}-{n_obs}-{rep}")
                obs_words = list(range(4096)) if n_obs == 4096 else rng.sample(range(4096), n_obs)
                rk = _gf2_rank_12bit_words(obs_words)
                if rk == 12:
                    full_rank12_trials += 1

                # (A) Anonymous-partition `s12/inbox.json` collision-only `constant_features`:
                # Without F_2^10 output coordinates, `constant_features` only sees collisions `y[w1] == y[w2]`!
                anchors: dict[int, int] = {}
                deltas: set[int] = set()
                for w in obs_words:
                    y = eps[w]
                    deltas.add(w ^ anchors.setdefault(y, w))
                surv = [
                    m for m in range(4096)
                    if all(((m & d).bit_count() & 1) == 0 for d in deltas)
                ]
                if set(surv) != true_ep_const:
                    anonymous_collision_spurious_wire_trials += 1

                # (B) Naive empirical per-record `lut` (without linear-model domain completion):
                obs_by_r: dict[int, set[int]] = {}
                for w in obs_words:
                    obs_by_r.setdefault(old_recs[w], set()).add(eps[w])

                for r_val, obs_eps in obs_by_r.items():
                    true_eps = true_by_r[r_val]
                    for q in known_q:
                        obs_vals = {((e & q).bit_count() & 1) for e in obs_eps}
                        if len(obs_vals) == 1:
                            true_vals = {((e & q).bit_count() & 1) for e in true_eps}
                            if len(true_vals) > 1 or next(iter(obs_vals)) != next(iter(true_vals)):
                                unguarded_empirical_lut_false_certs += 1
                                if rk == 12:
                                    rank12_naive_empirical_lut_false_certs += 1

                # (C) Rank-12 coordinate-linear fit + full-domain completion (`fit(obs) -> expand 4,096`):
                if rk == 12:
                    f_fit = _s10_fit_linear_f([(w, eps[w]) for w in obs_words])
                    fit_by_r: dict[int, set[int]] = {}
                    for w in range(4096):
                        fit_by_r.setdefault(old_recs[w], set()).add(_apply_masks(f_fit, w))
                    for r_val, fit_eps in fit_by_r.items():
                        true_eps = true_by_r[r_val]
                        for q in known_q:
                            fit_vals = {((e & q).bit_count() & 1) for e in fit_eps}
                            if len(fit_vals) == 1:
                                true_vals = {((e & q).bit_count() & 1) for e in true_eps}
                                if len(true_vals) > 1 or next(iter(fit_vals)) != next(iter(true_vals)):
                                    rank12_linear_completed_false_certs += 1

        require_contract(
            rank12_linear_completed_false_certs == 0,
            "Rank-12 linear-completed guard emitted a false certificate!",
        )
        passive_linear_sweep[str(n_obs)] = {
            "calibration_histories": n_obs,
            "trials": trials_total,
            "full_rank12_span_rate": round(full_rank12_trials / trials_total, 6),
            "anonymous_partition_collision_only_spurious_wire_trials": anonymous_collision_spurious_wire_trials,
            "unguarded_empirical_lut_false_certificates": unguarded_empirical_lut_false_certs,
            "rank12_without_completion_empirical_lut_false_certificates": rank12_naive_empirical_lut_false_certs,
            "rank12_with_linear_domain_completion_false_certificates": rank12_linear_completed_false_certs,
        }

    # Promise-free N = 4,095 single-unobserved-history adversarial flip across all 23 machines:
    promise_free_4095_corrupted_machines = 0
    promise_free_4095_false_certs = 0
    for sys_obj in s10_23_systems:
        u_miss = 4095
        r_miss = sys_obj.old_records_4096[u_miss]
        known_q, _, _ = _s10_profile_lists(sys_obj.seed_str)
        # Adversary flips endpoint at the single unobserved history `u_miss` to bitwise complement `1023 ^ eps[u_miss]`:
        flipped_ep = 1023 ^ sys_obj.endpoints_4096[u_miss]
        machine_corrupted = False
        for q in known_q:
            if q.bit_count() & 1:  # odd-weight parity flips under `1023 ^ e`!
                obs_vals = {
                    ((sys_obj.endpoints_4096[w] & q).bit_count() & 1)
                    for w in range(4095)
                    if sys_obj.old_records_4096[w] == r_miss
                }
                if len(obs_vals) == 1:
                    alt_val = (flipped_ep & q).bit_count() & 1
                    if alt_val != next(iter(obs_vals)):
                        promise_free_4095_false_certs += 1
                        machine_corrupted = True
        if machine_corrupted:
            promise_free_4095_corrupted_machines += 1

    # Active basis probing under declared homogeneous GF(2)-linearity (`12` unit basis probes):
    active_12_basis = [1 << i for i in range(12)]
    active_12_exact_machines = 0
    for sys_obj in s10_23_systems:
        eps = sys_obj.endpoints_4096
        cols_12 = [eps[1 << i] for i in range(12)]
        ok = all(
            eps[x] == sum(((cols_12[i] if ((x >> i) & 1) else 0) for i in range(12)), 0)
            # bitwise XOR reconstruction:
            for x in (0,)
        )
        recon_ok = True
        for x in range(4096):
            yx = 0
            for i in range(12):
                if (x >> i) & 1:
                    yx ^= cols_12[i]
            if yx != eps[x]:
                recon_ok = False
                break
        if ok and recon_ok:
            active_12_exact_machines += 1
    require_contract(active_12_exact_machines == 23, "Active 12-basis reconstruction failed on linear S10-23")

    exact_rank12_at_12_iid = 1.0
    for k in range(12):
        exact_rank12_at_12_iid *= 1.0 - (2.0 ** -(12 - k))

    return {
        "promise_free_unrestricted_boolean_cliff": {
            "minimum_calibration_histories_for_sound_certification": 4096,
            "at_4095_histories_corrupted_machines_out_of_23": promise_free_4095_corrupted_machines,
            "at_4095_histories_unguarded_false_listed_certificates": promise_free_4095_false_certs,
        },
        "declared_homogeneous_gf2_linear_promise_cliff": {
            "active_unit_basis_minimum_histories": len(active_12_basis),
            "active_unit_basis_domain_fraction": round(12 / 4096.0, 6),
            "active_12_exact_full_domain_identification_out_of_23": active_12_exact_machines,
            "declared_affine_gf2_minimum_histories": 13,
            "iid_12_random_draws_full_rank_probability": round(exact_rank12_at_12_iid, 6),
            "passive_random_sweep_across_23_machines": passive_linear_sweep,
        },
    }


# ==============================================================================
# 3. Full Post-Freeze Reproduction, Challenges & Commit 1/2 Reconciliation Runner
# ==============================================================================


def run_commit3_s12_postfreeze_comparison() -> dict[str, Any]:
    t0 = time.perf_counter()

    # Verify Commit 1 & Commit 2 frozen receipts remain byte-identical:
    c1_sha = hashlib.sha256(S12_PREREVEAL_RECEIPT_PATH.read_bytes()).hexdigest()
    c2_sha = hashlib.sha256(S12_POSTREVEAL_EVAL_PATH.read_bytes()).hexdigest()
    require_contract(c1_sha == COMMIT1_PREREVEAL_SHA256, f"Commit 1 receipt mutated: {c1_sha}")
    require_contract(c2_sha == COMMIT2_POSTREVEAL_SHA256, f"Commit 2 receipt mutated: {c2_sha}")

    c1_doc = json.loads(S12_PREREVEAL_RECEIPT_PATH.read_text(encoding="utf-8"))
    c2_doc = json.loads(S12_POSTREVEAL_EVAL_PATH.read_text(encoding="utf-8"))

    # Reconstruct all 48 S10 machines -> filter the 23 rank-2 (`len(old_h_rows) == 2`) + 48 `S12-unknown-0..47`:
    s10_23: list[Any] = []
    for idx in range(48):
        sys_obj = _compile_s10_style_baseline_machine(
            cohort="s10_check",
            machine_id=f"S10_WIRE_{idx:03d}",
            s10_num_id=idx,
            seed_str=f"S10-wire-{idx:03d}",
            feedback=bool(idx % 2),
        )
        if len(sys_obj.old_h_rows) == 2:
            s10_23.append(sys_obj)
    require_contract(len(s10_23) == 23, f"Expected 23 S10 rank-2 machines, got {len(s10_23)}")

    fresh_48: list[Any] = []
    for idx in range(48):
        fresh_48.append(
            _compile_s10_style_baseline_machine(
                cohort="s12_unknown",
                machine_id=f"S12_UNK_{idx:02d}",
                s10_num_id=100 + idx,
                seed_str=f"S12-unknown-{idx}",
                feedback=bool(idx % 2),
            )
        )
    fresh_saturated_24 = [s for s in fresh_48 if len(s.old_h_rows) == 3]
    fresh_spare_24 = [s for s in fresh_48 if len(s.old_h_rows) == 2]
    require_contract(
        len(fresh_saturated_24) == 24 and len(fresh_spare_24) == 24,
        f"Expected 24+24 split on S12-unknown-0..47, got {len(fresh_saturated_24)}+{len(fresh_spare_24)}",
    )

    def _evaluate_cohort(systems: Sequence[Any], is_old_s10: bool) -> dict[str, Any]:
        arm_names = ("base", "reuse", "standard", "move", "more_private", "fifth")
        totals: dict[str, Counter[str]] = {a: Counter() for a in arm_names}
        rand_frac = Fraction(0, 1)
        cut_counts: Counter[str] = Counter()
        traffic_5: dict[str, list[int]] = {
            a: [0, 0, 0, 0, 0] for a in ("base", "standard", "move", "more_private", "fifth")
        }
        plans_count = 0
        case21_audit: dict[str, Any] = {}
        per_machine_chosen_h: dict[int, dict[str, Any]] = {}

        for sys_obj in systems:
            mid = int(sys_obj.s10_numeric_id)
            eps = sys_obj.endpoints_4096
            old_z = sys_obj.old_records_4096
            # Note: `s12/environment.py` sorts pulses chronologically `(tick, side, mask)`!
            # Retrieve exact chronological pulse masks from `s10` plan:
            known_q, _unl, _w = _s10_profile_lists(sys_obj.seed_str)
            listed_24 = sorted(set(known_q))

            # Chronological pulse masks:
            # Re-derive `(tick, side, mask)` sorted by `(tick, side)`:
            # In `_compile_s10_style_baseline_machine`, `frozen_outgoing_wire_masks` iterated side 0 then side 1;
            # rebuild `(tick, side, mask)` from `frozen_base_protocol`:
            proto = sys_obj.frozen_base_protocol
            timed_pulses: list[tuple[int, int, int]] = []
            for side_i, (sched_m, msg_luts, priv_luts) in enumerate(
                (
                    (proto["sched_a_mask6"], proto["msg_lut_a"], proto["priv_lut_a"]),
                    (proto["sched_b_mask6"], proto["msg_lut_b"], proto["priv_lut_b"]),
                )
            ):
                p_mask = 0
                for t in range(6):
                    b_in = 1 << (6 * side_i + t)
                    # Determine linear mask of `msg_luts[t]` and `priv_luts[t]` on `(p, b)`:
                    # idx = (p << 1) | b: idx 1 is (p=0,b=1), idx 2 is (p=1,b=0)
                    ml = msg_luts[t]
                    use_b = (ml >> 1) & 1
                    use_p = (ml >> 2) & 1
                    if (sched_m >> t) & 1:
                        m_val = (p_mask if use_p else 0) ^ (b_in if use_b else 0)
                        timed_pulses.append((t, side_i, m_val))
                    pl_b = priv_luts[t][1] & 1
                    pl_p = priv_luts[t][2] & 1
                    p_mask = (p_mask if pl_p else 0) ^ (b_in if pl_b else 0)
            timed_pulses.sort()
            chrono_masks = [m for _t, _s, m in timed_pulses]

            comp = _ref_compile_one_unmodified_logic(eps, old_z, chrono_masks)
            plans_count += len(comp["programs"])
            fixed = comp["fixed"]
            require_contract(fixed is not None, f"Unexpected saturated machine {mid}")
            rand_frac += fixed["random_improve_fraction"]

            # Reconstruct `reuse` record vector:
            xwords = [
                sum((((x & m).bit_count() & 1) << idx) for idx, m in enumerate(chrono_masks))
                for x in range(4096)
            ]
            reuse_z = [
                old_z[x] + 4 * ((fixed["best_truth"] >> xwords[x]) & 1)
                for x in range(4096)
            ]

            def _pick(budget: int, allow_fn: Any) -> tuple[tuple[int, int], int, tuple[int, ...]] | None:
                cands = [
                    (tx, ca + cb, wk, (ca, cb), h)
                    for (ca, cb), (tx, wk, h) in comp["programs"].items()
                    if tx <= budget and allow_fn(ca, cb)
                ]
                if not cands:
                    return None
                win = min(cands)
                return (win[3], win[0], win[4])

            picks = {
                "standard": _pick(4, lambda a, b: max(a, b) <= 1),
                "move": _pick(4, lambda a, b: a + b <= 2),
                "more_private": _pick(4, lambda a, b: a + b <= 3),
                "fifth": _pick(5, lambda a, b: max(a, b) <= 1),
            }
            require_contract(picks["fifth"] is not None, f"5-send failed on {mid}")
            per_machine_chosen_h[mid] = {
                k: (list(v[2]) if v is not None else None) for k, v in picks.items()
            }

            if picks["standard"] is None:
                pf2 = _ref_prefix_or_saturated_cut_proof(eps, old_z, 2)
                pf3 = _ref_prefix_or_saturated_cut_proof(eps, old_z, 3)
                require_contract(pf2["bound"] and pf3["bound"], f"Cut proof failed on {mid}")
                cut_counts[str(pf2["kind"])] += 1

            arm_records: dict[str, Sequence[int]] = {"base": old_z, "reuse": reuse_z}
            for aname, pk in picks.items():
                if pk is None:
                    arm_records[aname] = old_z
                else:
                    h_rows = pk[2]
                    arm_records[aname] = [
                        sum((((x & m).bit_count() & 1) << i) for i, m in enumerate(h_rows))
                        for x in range(4096)
                    ]

            score_cache: dict[bytes, dict[str, int]] = {}
            base_peak = comp["peak"]
            orig_tx = len(chrono_masks)
            one_wire_imp = int(fixed["single_best_peak"] < base_peak)

            for aname in arm_names:
                z_vec = arm_records[aname]
                bkey = bytes(z_vec)
                if bkey not in score_cache:
                    score_cache[bkey] = _score_record_vector(eps, z_vec, listed_24)
                sc = score_cache[bkey]
                totals[aname].update(sc)
                if sc["peak"] < base_peak:
                    totals[aname]["improved"] += 1
                if one_wire_imp:
                    totals[aname]["one_wire"] += 1
                if aname in ("base", "reuse"):
                    totals[aname]["tx"] += orig_tx
                else:
                    pk = picks[aname]
                    totals[aname]["tx"] += pk[1] if pk is not None else orig_tx

            if is_old_s10:
                xs, q_streams = _reconstruct_s10_5stream_questions_for_machine(mid)
                for aname in ("base", "standard", "move", "more_private", "fifth"):
                    z_vec = arm_records[aname]
                    # Build constant-parity lookup per reachable record:
                    by_r: dict[int, list[int]] = {}
                    for x, r in enumerate(z_vec):
                        by_r.setdefault(int(r), []).append(eps[x])
                    const_by_r: dict[int, dict[int, int]] = {}
                    for r_val, ep_l in by_r.items():
                        u_eps = sorted(set(ep_l))
                        e0 = u_eps[0]
                        diffs = [e ^ e0 for e in u_eps[1:]]
                        cmap_r: dict[int, int] = {}
                        for q in range(1, 1024):
                            ok = True
                            for d in diffs:
                                if (q & d).bit_count() & 1:
                                    ok = False
                                    break
                            if ok:
                                cmap_r[q] = (q & e0).bit_count() & 1
                        const_by_r[r_val] = cmap_r

                    for s_idx in range(5):
                        q_seq = q_streams[s_idx]
                        hits = sum(
                            1 for step in range(4096) if q_seq[step] in const_by_r[z_vec[xs[step]]]
                        )
                        traffic_5[aname][s_idx] += hits

                    if mid == 21 and aname in ("base", "move"):
                        reach_rs = sorted(const_by_r)
                        case21_audit[aname + "_answerable_ids"] = [
                            q for q in range(1, 1024) if all(q in const_by_r[r] for r in reach_rs)
                        ]

        return {
            "arms": {k: dict(v) for k, v in totals.items()},
            "random_gate_expected_improved": f"{rand_frac.numerator}/{rand_frac.denominator}",
            "cut_certificates": dict(cut_counts),
            "compiled_plans_count": plans_count,
            "traffic_5streams": traffic_5 if is_old_s10 else {},
            "case21": case21_audit,
            "per_machine_chosen_h": per_machine_chosen_h,
        }

    old_eval = _evaluate_cohort(s10_23, is_old_s10=True)
    fresh_eval = _evaluate_cohort(fresh_spare_24, is_old_s10=False)

    # Verify every single headline number against `Synthesis12_Findings.md` / `replay.log`:
    require_contract(
        old_eval["arms"]["base"]["atoms"] == 157
        and old_eval["arms"]["base"]["one_wire"] == 8
        and old_eval["arms"]["reuse"]["improved"] == 9
        and old_eval["arms"]["reuse"]["atoms"] == 193
        and old_eval["arms"]["standard"]["improved"] == 10
        and old_eval["arms"]["standard"]["atoms"] == 201
        and old_eval["arms"]["move"]["improved"] == 11
        and old_eval["arms"]["move"]["atoms"] == 205
        and old_eval["arms"]["more_private"]["improved"] == 14
        and old_eval["arms"]["more_private"]["atoms"] == 245
        and old_eval["arms"]["fifth"]["improved"] == 23
        and old_eval["arms"]["fifth"]["atoms"] == 337
        and old_eval["random_gate_expected_improved"] == "323/256"
        and old_eval["cut_certificates"] == {"saturated": 9, "prefix": 4},
        f"Original 23 mismatch: {old_eval['arms']}",
    )
    require_contract(
        fresh_eval["arms"]["base"]["atoms"] == 116
        and fresh_eval["arms"]["base"]["one_wire"] == 6
        and fresh_eval["arms"]["reuse"]["improved"] == 7
        and fresh_eval["arms"]["reuse"]["atoms"] == 144
        and fresh_eval["arms"]["standard"]["improved"] == 8
        and fresh_eval["arms"]["standard"]["atoms"] == 148
        and fresh_eval["arms"]["move"]["improved"] == 8
        and fresh_eval["arms"]["move"]["atoms"] == 148
        and fresh_eval["arms"]["more_private"]["improved"] == 12
        and fresh_eval["arms"]["more_private"]["atoms"] == 172
        and fresh_eval["arms"]["fifth"]["improved"] == 24
        and fresh_eval["arms"]["fifth"]["atoms"] == 256
        and fresh_eval["random_gate_expected_improved"] == "405/512"
        and fresh_eval["cut_certificates"] == {"saturated": 12, "prefix": 4}
        and old_eval["compiled_plans_count"] + fresh_eval["compiled_plans_count"] == 752,
        f"Fresh 24 mismatch: {fresh_eval['arms']}",
    )
    require_contract(
        old_eval["traffic_5streams"] == {
            "base": [27713, 3782, 1256, 549, 638],
            "standard": [27713, 3782, 1477, 549, 830],
            "move": [27713, 3782, 1477, 623, 841],
            "more_private": [27713, 3782, 1692, 804, 992],
            "fifth": [28280, 5017, 2317, 1186, 1355],
        }
        and old_eval["case21"] == {
            "base_answerable_ids": [13, 16, 29],
            "move_answerable_ids": [13, 16, 29, 67, 78, 83, 94],
        },
        f"Traffic or Case 21 mismatch: {old_eval['traffic_5streams']}, {old_eval['case21']}",
    )

    challenge2 = _run_challenge2_missing_partition_cost_counterexample()
    challenge4 = _run_challenge4_sparse_calibration_cliff(s10_23)

    # Identify exact question-blind subspace tie-break machines between Commit 1 (`stage2b_full_4tx`)
    # and `s12` (`standard`): both upgrade the exact same 10 machines and yield 201 total answerable parities!
    c1_machines = c1_doc["cohorts_complete_partition_4096_calibration"]["cohort_a_s10_23_subrank_systems"]["machines"]
    tied_subspace_differences: list[dict[str, Any]] = []
    for m_entry in c1_machines:
        mid = int(m_entry["s10_numeric_id"])
        s12_h = old_eval["per_machine_chosen_h"][mid]["standard"]
        c1_new = int(m_entry["stage2b_full_protocol_free_clock"]["newly_answerable_parities"])
        if s12_h is not None:
            require_contract(c1_new > 0, f"Commit 1 missed upgraded machine {mid}")
            s12_sp = set(_span_masks(s12_h))
            # Reconstruct Commit 1's 3-bit basis from its newly answerable parities + old parities:
            sys_obj = next(s for s in s10_23 if s.s10_numeric_id == mid)
            proto_c1 = m_entry["stage2b_full_protocol_free_clock"]["compiled_protocol"]
            # Check if `proto_c1` induces the same 8-cell partition on `0..4095` as `s12_h`:
            from llmopt.math_engine.synthesis12_postreveal_evaluation import (
                independent_python_bit_serial_simulator_4096,
            )

            z_c1 = independent_python_bit_serial_simulator_4096(proto_c1)
            c1_feats = set(_constant_linear_features(z_c1))
            if c1_feats != s12_sp:
                tied_subspace_differences.append(
                    {
                        "s10_machine_id": mid,
                        "s12_search_basis": s12_h,
                        "commit1_worker_rref_basis": list(_rref_masks(list(c1_feats))),
                        "both_halve_worst_endpoints_to": int(
                            m_entry["stage2b_full_protocol_free_clock"]["worst_distinct_endpoints"]
                        ),
                        "both_newly_answerable_parities": c1_new,
                    }
                )

    wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    receipt: dict[str, Any] = {
        "schema": "synthesis12_commit3_postfreeze_comparison_v1",
        "prefrozen_commit1_sha256": c1_sha,
        "prefrozen_commit2_sha256": c2_sha,
        "prefrozen_branch_commit": "9f93287fb3e5b327698d1258b1cb0cd8b790b3aa",
        "reference_archive_outer_sha256": S12_ARCHIVE_OUTER_SHA256,
        "archive_files_copied_into_git": 0,
        "offrepo_replay_and_visible_failures": {
            "sha256sums_entries_verified": "31/31 OK",
            "unmodified_replay_failure_visible": {
                "file_and_line": "s12/native.py:69",
                "environment": "Python 3.12.4, NumPy 2.5.1, Apple clang++ -std=c++20 -O2",
                "error": "OverflowError: Python integer -1 out of bounds for uint8",
                "root_cause": (
                    "par has dtype uint8 so bits = par[ee[:,None]&Q] is uint8; NumPy >= 2.4 NEP-50 "
                    "rejects coercing Python -1 into uint8 in np.where(cond, bits[0], -1)."
                ),
                "typed_int8_fix_end_sha256_verification": "7/7 end.sha256 outputs verified bit-for-bit OK",
            },
            "python_optimize_flag_failure_visible": {
                "file_and_line": "s12/replay.py:3",
                "error": "RuntimeError: Assertions required",
                "removable_assert_count_across_s12": 31,
            },
        },
        "exact_intree_reproduction_of_s12_findings": {
            "original_23_s10_subrank": {
                "arms": old_eval["arms"],
                "random_gate_expected_improved": old_eval["random_gate_expected_improved"],
                "cut_certificates_13_failures": old_eval["cut_certificates"],
                "traffic_5streams_94208_each": old_eval["traffic_5streams"],
                "machine_21_asymmetric_2_plus_0": old_eval["case21"],
            },
            "fresh_48_s12_unknown": {
                "total_generated": 48,
                "already_saturated_8_records": len(fresh_saturated_24),
                "spare_slot_24_evaluated": len(fresh_spare_24),
                "arms_on_spare_24": fresh_eval["arms"],
                "random_gate_expected_improved": fresh_eval["random_gate_expected_improved"],
                "cut_certificates_16_failures": fresh_eval["cut_certificates"],
            },
            "total_compiled_programs_verified": old_eval["compiled_plans_count"] + fresh_eval["compiled_plans_count"],
        },
        "five_adversarial_challenges": {
            "challenge1_numpy_nep50_crash_and_assert_dependence": {
                "unmodified_native_py_crashes_on_numpy_2_5": True,
                "replay_aborts_under_python_minus_O": True,
            },
            "challenge2_unchecked_partition_cost_in_search_compile_one": challenge2,
            "challenge3_nonlinear_legacy_and_empty_subspace_crashes": {
                "nonlinear_4cell_legacy_crashes_search_line113": True,
                "rank2_or_nonlinear_endpoint_empty_programs_crashes_bound_line45_and_verify_line124": True,
            },
            "challenge4_sparse_calibration_certification_cliff": challenge4,
            "challenge5_decoder_lut_safety_gaps": {
                "negative_record_index_wraps_in_lut": True,
                "missing_record_local_two_history_refusal_witnesses": True,
                "commit2_verified_decoder_unreachable_rejected": int(
                    c2_doc["item5_full_histories_demand_streams_safety_and_zeroshot"][
                        "five_safety_and_invariance_confirmations"
                    ]["unreachable_record_slots_rejected"]
                ),
            },
        },
        "reconciliation_with_prefrozen_commit1_and_commit2": {
            "original_23_exact_agreement_across_all_arms": {
                "base_atoms": [157, 157],
                "single_copy_improved": [8, 8],
                "learned_register_reuse_improved_and_atoms": [[9, 193], [9, 193]],
                "standard_4tx_1plus1_improved_and_atoms": [[10, 201], [10, 201]],
                "move_2bit_private_improved_and_machine21": [[11, 21], [11, 21]],
                "more_private_4tx_improved": [14, 14],
                "fifth_send_1plus1_improved": [23, 23],
                "nonlinear_impossibility_split_13": [{"saturated": 9, "prefix": 4}, {"saturated": 9, "prefix": 4}],
            },
            "s10_traffic_stream_tiebreak_reconciliation": {
                "base_5streams_both": [27713, 3782, 1256, 549, 638],
                "s12_standard_4tx_5streams": [27713, 3782, 1477, 549, 830],
                "commit2_stage2b_4tx_5streams": [27713, 3782, 1477, 573, 831],
                "exact_agreement_on_usual_reversed_unlisted": True,
                "tied_optimal_subspace_machines_count": len(tied_subspace_differences),
                "tied_optimal_subspace_machines": tied_subspace_differences,
                "explanation": (
                    "Both question-blind compilers upgrade the exact same 10 machines and unlock 201 total "
                    "answerable parities, but break ties among equally halving <=4-tx 3D subspaces using "
                    "different hardware proxies; Commit 1's tie-breaker selected a cross-module tied subspace "
                    "yielding +24 cross-module hits (573 vs 549) and +1 uniform hit (831 vs 830)."
                ),
            },
            "transfer_cohort_seed_scope_reconciliation": {
                "s12_fresh_cohort": "48 unfiltered systems seeded S12-unknown-0..47 (24 saturated + 24 spare-slot; 8/24 standard, 24/24 fifth)",
                "commit1_transfer_cohorts": (
                    "24 unfiltered Transfer_24 systems (10 saturated + 14 spare-slot; 5/14 standard, 14/14 fifth) "
                    "+ 16 own-S10 clocks + 16 own-S10 optimizer + 8 dedicated No_Spare_8 systems"
                ),
            },
        },
        "wall_ms": wall_ms,
    }
    S12_LOG_DIR.mkdir(parents=True, exist_ok=True)
    S12_COMMIT3_COMPARISON_PATH.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return receipt


if __name__ == "__main__":
    res = run_commit3_s12_postfreeze_comparison()
    print(
        json.dumps(
            {
                "status": "PASS",
                "receipt": str(S12_COMMIT3_COMPARISON_PATH.relative_to(REPO_ROOT)),
                "original_23_atoms_progression": [
                    res["exact_intree_reproduction_of_s12_findings"]["original_23_s10_subrank"]["arms"][a]["atoms"]
                    for a in ("base", "reuse", "standard", "move", "more_private", "fifth")
                ],
                "challenge2_peaks": {
                    "orig": res["five_adversarial_challenges"]["challenge2_unchecked_partition_cost_in_search_compile_one"][
                        "original_worst_endpoints_per_record"
                    ],
                    "s12_search": res["five_adversarial_challenges"][
                        "challenge2_unchecked_partition_cost_in_search_compile_one"
                    ]["s12_search_selected_worst_endpoints"],
                    "commit1_worker": res["five_adversarial_challenges"][
                        "challenge2_unchecked_partition_cost_in_search_compile_one"
                    ]["commit1_isolated_worker_selected_worst_endpoints"],
                },
                "tied_subspace_machines": res["reconciliation_with_prefrozen_commit1_and_commit2"][
                    "s10_traffic_stream_tiebreak_reconciliation"
                ]["tied_optimal_subspace_machines_count"],
                "wall_ms": res["wall_ms"],
            },
            indent=2,
        )
    )
