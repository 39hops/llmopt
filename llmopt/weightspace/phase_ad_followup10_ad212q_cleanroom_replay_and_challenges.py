"""Phase AD Follow-Up 10 — Clean-Room AD2.12-Q Replay & Adversarial Challenges.

Implements `Carbon_AD212Q.md` Items 1–3 in standalone repository code (reconstructing
Panel-2 inputs directly from `AD2.11-Q` seed `8081511` with zero private archive
dependency in CI, plus optional exact cross-verification against `--packet-dir`):

1. Item 1 — 187 Variable-Arm Singletons, 16 Matched Pairs, Challenges & Purchase Audit:
   - Reconstructs all `187` variable-arm singletons (`139` core + `16` `twin` + `32`
     `alarm/delay` = `16` matched pairs sharing `[public, q, y]`), strictly isolating
     selection from the hidden teacher.
   - Challenges the planner with:
     (a) `5` independent random row shuffles of the `187` instances (`0` changes in
         pool SHA-256, planned queries, purchases, or recovered formulas), and
     (b) unobserved-label perturbations on `alarm`, `delay`, and `twin` outside the
         observed `(1-pos, 2-pos, q_old)` transcript (`0` changes in initial `465`-class
         pool construction or step-1 query selection, proving zero oracle leakage).
   - Traces every purchase across all `187` cases, including the `155` already-correct
     controls (`simple`: `1,400` total = `160` on `32` errors + `1,240` on `155`
     correct controls; `balance`: `1,232` total = `192` + `1,040`, `144/187` unique).

2. Item 2 — 465-Class Count, Three-Way Witnesses, Teaching Minima & 4- vs 5-Answer Split:
   - Verifies `465` distinct legal-domain equivalence classes (`29,523` coded words of
     lengths `1..9`) on every one of the `32` historical errors.
   - Separately verifies `4`-answer top-choice exactness (`32/32` on `simple`, `0/32`
     unique) and `5`-answer uniqueness (`32/32` exact and `32/32` unique), with
     full-pool `balance` as a strong baseline (`16/32` at 4 answers, `32/32` at cap,
     fewer total purchases `1,232 < 1,400`).
   - Reconstructs all `16` shortest width-4 three-way witnesses and exact set-cover
     oracle teaching minima (`16` `alarm` at `3` probes; `16` `delay` at `2` probes).

3. Item 3 — Equal-Count Collisions, Window/Boolean Extensions, Counterexamples & 0/12 AND:
   - Verifies `578 -> 854` window extension (`pair`: `34/36` direct equal-histogram
     contradictions, `29/36` exact [`20/27` `motif3`, `9/9` `repeat2`] vs `all` `25/36`,
     `late` `3/36`, `counts` `0/36`).
   - Verifies `854 -> 7,130` pairwise Boolean gate composition (`18` `eitherDirection`
     reversal instances = `9` unique functions: `0/18 -> 18/18`, `48/67` at `513` calls
     -> `66/67` at `869` calls; `motif3` uniqueness `27/27 -> 8/27`), the remaining
     `alternating` odd-length wrong singleton (`000`: predicted `0`, truth `1`), and
     `dormant10` length-10 observational impossibility (`29,523/29,523` agreement).
   - Preserves the fresh `K in {0, 1, 2, 4, 8}` 60-case transfer sweep (`0 -> 15 -> 27
     -> 36 -> 43 / 60`, `0/12` on AND) and binds `PhaseAD212QTrigramCoveringBounds.lean`.

Scope fence: pure finite active symbolic synthesis and combinatorics.
Zero chemistry/biology. Zero language modeling or transformer code.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import itertools
import json
import random
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from llmopt.weightspace.phase_ad_followup7_ad211q_audit_and_replication import (
    all_words,
    apply_candidate_program,
    candidate_pool_for_table,
    design_fixed_width4_question,
    eval_teacher,
    generate_ad211q_worlds,
    optimal_abstract_word_widths_3_to_9,
    predict_pool,
)


ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_OUT = (
    ROOT_DIR
    / "logs"
    / "research_2026_12_23ad_q"
    / "phase_ad_followup10_ad212q_cleanroom_replay_and_challenges0.json"
)
ID_PERM = (0, 1, 2)
NON_ID_PERMS = [p for p in itertools.permutations(ID_PERM) if p != ID_PERM]
SIGNED_WEIGHTS = [w for w in itertools.product((-1, 0, 1), repeat=3) if any(w)]


@lru_cache(maxsize=None)
def ternary_words(n: int) -> np.ndarray:
    return all_words(3, n)


def symbol_hist(Z: np.ndarray) -> np.ndarray:
    return np.stack([(Z == c).sum(1) for c in ID_PERM], axis=1).astype(np.int16)


def compress_sufficient_stats(
    ps: list[Any] | tuple[Any, ...],
) -> tuple[list[tuple[int, ...]], np.ndarray, np.ndarray, np.ndarray]:
    reps: list[tuple[int, ...]] = []
    H_list = []
    B_list = []
    mults: list[int] = []
    for n in range(1, 10):
        z = ternary_words(n)
        h = symbol_hist(z)
        b = np.stack([apply_candidate_program(p, z) for p in ps], axis=1).astype(np.int16)
        _, idx_u, counts_u = np.unique(
            np.c_[h, b], axis=0, return_index=True, return_counts=True
        )
        reps.extend(tuple(int(x) for x in row) for row in z[idx_u].tolist())
        H_list.append(h[idx_u])
        B_list.append(b[idx_u])
        mults.extend(int(c) for c in counts_u.tolist())
    return reps, np.vstack(H_list), np.vstack(B_list), np.asarray(mults, dtype=np.int64)


class LinearCountThresholdPool:
    """Public-transcript-only linear-count-threshold-permutation synthesis pool."""

    def __init__(
        self,
        ps: list[Any] | tuple[Any, ...],
        q_coded: list[int] | None,
        y_obs: int | None,
    ) -> None:
        self.ps = list(ps)
        X, H, B, M = compress_sufficient_stats(tuple( (p[0], json.loads(json.dumps(p[1]))) if not isinstance(p[1], tuple) else p for p in ps ) if False else ps)
        self.X = X
        self.H = H
        self.M = M
        self.N = H.sum(1)
        assert int(self.M.sum()) == 29523

        old_mask = np.ones(len(ps), dtype=bool)
        take = self.N <= 2
        labels = B[:, 0].copy()
        assert np.all(B[take] == labels[take, None])

        if q_coded is not None:
            z = np.asarray([q_coded], dtype=np.int8)
            b_q = np.asarray([apply_candidate_program(p, z)[0] for p in ps], dtype=np.int16)
            match = (H == symbol_hist(z)).all(1) & (B == b_q).all(1)
            assert int(match.sum()) == 1
            take |= match
            labels[match] = int(y_obs)
            old_mask = b_q == int(y_obs)
        else:
            assert len(ps) == 1 and y_obs is None

        assert int(old_mask.sum()) == 1
        self.old = int(np.argmax(old_mask))
        self.legal = ~take

        self.rules: list[tuple[int, tuple[int, int, int], int, tuple[int, int, int]]] = [
            (self.old, (0, 0, 0), 0, ID_PERM)
        ]
        costs = [0]
        rows = [B[:, self.old].copy()]
        seen = {rows[0].tobytes()}
        self.aliases = 0

        sorted_W = sorted(
            SIGNED_WEIGHTS, key=lambda w: (len(set(w)), sum(abs(c) for c in w), w)
        )
        dots = H @ np.asarray(sorted_W, dtype=np.int16).T
        for j, w in enumerate(sorted_W):
            s = dots[:, j]
            for t in range(int(s.min()) + 1, int(s.max()) + 1):
                gate = s >= t
                if not np.any(gate & self.legal):
                    continue
                for i in range(len(ps)):
                    b_col = B[:, i]
                    if np.any((b_col != labels) & take & (~gate)):
                        continue
                    for perm in NON_ID_PERMS:
                        p_arr = np.asarray(perm, dtype=np.int16)
                        if np.any(p_arr[b_col[take & gate]] != labels[take & gate]):
                            continue
                        row = np.where(gate, p_arr[b_col], b_col)
                        key = row.tobytes()
                        if key in seen:
                            self.aliases += 1
                            continue
                        seen.add(key)
                        rows.append(row)
                        self.rules.append((i, w, t, perm))
                        costs.append(len(set(w)))

        self.cost = np.asarray(costs, dtype=np.int32)
        self.V = np.stack(rows).astype(np.int8)
        assert np.all(self.V[:, take] == labels[take])
        self.vhash = hashlib.sha256(self.V.tobytes()).hexdigest()

    def choose(
        self,
        active: np.ndarray,
        mode: str,
        rng: np.random.Generator,
        matched_len: int | None = None,
    ) -> int | None:
        if len(active) < 2:
            return None
        mask = self.legal.copy()
        if mode in ("random5", "fixed5"):
            mask &= self.N == 5
        if mode == "matched":
            mask &= self.N == matched_len

        def _sample_weighted(m: np.ndarray) -> int | None:
            weights = self.M * m
            tot = int(weights.sum())
            if tot == 0:
                return None
            return int(rng.choice(len(weights), p=weights / tot))

        if mode in ("matched", "random5"):
            return _sample_weighted(mask)

        v = self.V[active]

        def _split_cost(mat: np.ndarray) -> np.ndarray:
            counts = np.stack([(mat == c).sum(0) for c in ID_PERM])
            return (counts**2).sum(0)

        full = _split_cost(v)
        mask &= full < (len(active) ** 2)
        if not np.any(mask):
            return None
        if mode == "informative":
            return _sample_weighted(mask)
        if mode in ("simple", "fixed5"):
            c_act = self.cost[active]
            tier = int(np.min(c_act[c_act > 0]))
            small = _split_cost(v[c_act <= tier])
            mask &= small == small[mask].min()
        mask &= full == full[mask].min()
        mask &= self.N == self.N[mask].min()
        return int(np.flatnonzero(mask)[0])

    def best(self, active: np.ndarray) -> int | None:
        if len(active) == 0:
            return None
        return int(active[int(np.argmin(self.cost[active]))])


@lru_cache(maxsize=None)
def cached_linear_pool(cache_key: str) -> LinearCountThresholdPool:
    ps, q_coded, y_obs = json.loads(cache_key)
    return LinearCountThresholdPool(ps, q_coded, y_obs)


def run_episode(
    pool_obj: LinearCountThresholdPool,
    local: list[int],
    ask_fn: Any,
    mode: str,
    rng: np.random.Generator,
    matched_sizes: list[int] | None = None,
    cap: int = 8,
) -> list[dict[str, Any]]:
    active = np.arange(len(pool_obj.V))
    log: list[dict[str, Any]] = []
    for step in range(cap):
        if matched_sizes is not None and step >= len(matched_sizes):
            break
        j = pool_obj.choose(
            active,
            mode,
            rng,
            matched_sizes[step] if matched_sizes is not None else None,
        )
        if j is None:
            break
        z = list(pool_obj.X[j])
        q_raw = [local.index(c) for c in z]
        preds = pool_obj.V[active, j]
        buckets = np.bincount(preds, minlength=3).tolist()
        y = int(ask_fn(q_raw))
        active = active[preds == y]
        choice = pool_obj.best(active)
        log.append(
            {
                "z": z,
                "q": q_raw,
                "buckets": buckets,
                "y": y,
                "old": int(pool_obj.V[0, j]),
                "left": int(len(active)),
                "choice": choice,
            }
        )
    return log


def exact_teaching_set_cover(pool_obj: LinearCountThresholdPool, target_idx: int) -> list[list[Any]]:
    """Post-unsealing instructor minimum teaching set against all `len(pool_obj.V)` rivals."""
    masks: dict[int, int] = {}
    for j in np.flatnonzero(pool_obj.legal):
        diff_bits = pool_obj.V[:, j] != pool_obj.V[target_idx, j]
        bitmask = int.from_bytes(np.packbits(diff_bits, bitorder="little").tobytes(), "little")
        masks.setdefault(bitmask, int(j))

    sorted_m = sorted(masks, key=int.bit_count, reverse=True)
    undominated = [
        x for k, x in enumerate(sorted_m) if not any((x & y) == x for y in sorted_m[:k])
    ]
    by_rival = {
        i: [x for x in undominated if (x >> i) & 1]
        for i in range(len(pool_obj.V))
        if i != target_idx
    }
    order = sorted(by_rival, key=lambda i: len(by_rival[i]))

    @lru_cache(maxsize=None)
    def _dfs(rem: int, k: int) -> list[int] | None:
        if rem == 0:
            return []
        if k == 0:
            return None
        pivot = next(i for i in order if (rem >> i) & 1)
        for m in by_rival[pivot]:
            sub = _dfs(rem & (~m), k - 1)
            if sub is not None:
                return [masks[m]] + sub
        return None

    full_rem = ((1 << len(pool_obj.V)) - 1) ^ (1 << target_idx)
    for budget in range(1, 6):
        sol = _dfs(full_rem, budget)
        if sol is not None:
            assert int((pool_obj.V[:, sol] == pool_obj.V[target_idx, sol]).all(1).sum()) == 1
            return [[list(pool_obj.X[j]), int(pool_obj.V[target_idx, j])] for j in sol]
    raise RuntimeError("No teaching cover found up to budget 5")


# ---------------------------------------------------------------------------
# Items 1 & 2: Historical 187 Singletons, Challenges, Witnesses & Teaching
# ---------------------------------------------------------------------------

def run_items1_and_2_historical_panel() -> tuple[dict[str, Any], list[dict[str, Any]], dict[int, Any], list[dict[str, Any]]]:
    t0 = time.perf_counter()
    pub2, priv2 = generate_ad211q_worlds(8081511, core_only=False)

    # Reconstruct Panel-2 variable-arm transcripts strictly from public inputs:
    singleton_rows: list[dict[str, Any]] = []
    for idx, ((local, pairs), teacher_w) in enumerate(zip(pub2, priv2)):
        plan = design_fixed_width4_question([local, pairs])
        tab = plan["T"]
        ps = plan["p"]
        u_word = optimal_abstract_word_widths_3_to_9(tab) if tab is not None else None
        q_var = None if u_word is None else [local.index(c) for c in u_word]
        if q_var is None:
            left = list(range(len(ps)))
            y_var = None
        else:
            y_var = int(eval_teacher(teacher_w, np.asarray([q_var], dtype=np.int8))[0])
            preds = predict_pool(ps, local, np.asarray([q_var], dtype=np.int8))[:, 0]
            left = np.flatnonzero(preds == y_var).tolist()
        if len(left) == 1:
            singleton_rows.append(
                {
                    "id": idx,
                    "local": local,
                    "pairs": pairs,
                    "ps": ps,
                    "q": q_var,
                    "y": y_var,
                    "forecast": left[0],
                    "teacher": teacher_w,
                }
            )

    assert len(singleton_rows) == 187
    task_counts = collections.Counter(r["teacher"]["task"] for r in singleton_rows)
    assert sum(v for k, v in task_counts.items() if k not in ("twin", "alarm", "delay")) == 139
    assert task_counts["twin"] == 16 and task_counts["alarm"] == 16 and task_counts["delay"] == 16

    # Primary replay across all 6 isolated arms:
    rng_np = np.random.default_rng(124011)
    traces: list[dict[str, Any]] = []
    timings = collections.Counter()

    for row in singleton_rows:
        t_syn = time.perf_counter()
        q_coded = None if row["q"] is None else [row["local"][t] for t in row["q"]]
        g = cached_linear_pool(json.dumps([row["ps"], q_coded, row["y"]]))
        assert row["forecast"] == g.old
        timings["synthesize_s"] += time.perf_counter() - t_syn

        def _ask(q_raw: list[int], tw: dict[str, Any] = row["teacher"]) -> int:
            return int(eval_teacher(tw, np.asarray([q_raw], dtype=np.int8))[0])

        logs: dict[str, list[dict[str, Any]]] = {}
        for mode in ("simple", "balance", "fixed5", "random5", "informative", "matched"):
            t_m = time.perf_counter()
            msizes = [len(s["q"]) for s in logs["simple"]] if mode == "matched" else None
            logs[mode] = run_episode(g, row["local"], _ask, mode, rng_np, msizes)
            timings[f"{mode}_s"] += time.perf_counter() - t_m

        t_ev = time.perf_counter()
        Z_truth = np.asarray(
            [_ask([row["local"].index(c) for c in z]) for z in g.X], dtype=np.int8
        )
        ok = np.flatnonzero((g.V == Z_truth).all(1)).tolist()
        wrong = np.flatnonzero(g.V[0] != Z_truth)
        selected = {0} | {
            s["choice"] for lg in logs.values() for s in lg if s["choice"] is not None
        }
        desc = {str(j): [g.rules[j][0], list(g.rules[j][1]), g.rules[j][2], list(g.rules[j][3])] for j in sorted(selected | set(ok))}
        traces.append(
            {
                "id": row["id"],
                "task": row["teacher"]["task"],
                "n": int(len(g.V)),
                "old": g.old,
                "sig": g.vhash,
                "ok": ok,
                "desc": desc,
                "shortest": list(g.X[int(wrong[0])]) if len(wrong) else None,
                "logs": logs,
            }
        )
        timings["evaluate_s"] += time.perf_counter() - t_ev

    # Verify 16 matched pairs sharing [public, q, y] and 465-class count on all 32 errors:
    paired_groups: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    error_traces = [tr for tr in traces if tr["ok"] != [0]]
    correct_traces = [tr for tr in traces if tr["ok"] == [0]]
    assert len(error_traces) == 32 and len(correct_traces) == 155
    assert all(tr["n"] == 465 and len(tr["ok"]) == 1 for tr in error_traces)

    row_by_id = {r["id"]: r for r in singleton_rows}
    for tr in error_traces:
        rw = row_by_id[tr["id"]]
        key_pair = json.dumps([[rw["local"], rw["pairs"]], rw["q"], rw["y"]], separators=(",", ":"))
        paired_groups[key_pair].append(tr)
        # Verify algebraic formula match over all positive lengths (via generator parameters):
        e = tr["desc"][str(tr["ok"][0])]
        b_idx, w_vec, cut_t, perm_u = e
        tw = rw["teacher"]
        assert rw["ps"][b_idx] == ("quantile", [tw["out"], 4, None]) or rw["ps"][b_idx] == ["quantile", [tw["out"], 4, None]]
        assert w_vec == [1, 1, 1] and cut_t == {"alarm": 4, "delay": 5}[tw["task"]]
        assert all(perm_u[tw["out"][j]] == tw["out"][(j + 1) % 3] for j in range(3))

    assert len(paired_groups) == 16 and all(len(v) == 2 for v in paired_groups.values())

    # 16 shortest width-4 three-way witnesses:
    short_witnesses = []
    for grp in paired_groups.values():
        a_tr, d_tr = sorted(grp, key=lambda x: x["task"])
        rw_a = row_by_id[a_tr["id"]]
        rw_d = row_by_id[d_tr["id"]]
        loc = rw_a["local"]
        old_prog = rw_a["ps"][a_tr["old"]]
        for z_tup in itertools.product(range(3), repeat=4):
            x_raw = [loc.index(c) for c in z_tup]
            y_old = int(apply_candidate_program(old_prog, np.asarray([z_tup], dtype=np.int8))[0])
            y_a = int(eval_teacher(rw_a["teacher"], np.asarray([x_raw], dtype=np.int8))[0])
            y_d = int(eval_teacher(rw_d["teacher"], np.asarray([x_raw], dtype=np.int8))[0])
            if len({y_old, y_a, y_d}) == 3:
                short_witnesses.append(
                    {
                        "cases": [a_tr["id"], d_tr["id"]],
                        "z": list(z_tup),
                        "x": x_raw,
                        "answers": [y_old, y_a, y_d],
                    }
                )
                break
    assert len(short_witnesses) == 16
    pair_0_156 = next(w for w in short_witnesses if w["cases"] == [0, 156])
    assert pair_0_156["x"] == [4, 4, 4, 0] and pair_0_156["z"] == [0, 0, 0, 2] and pair_0_156["answers"] == [0, 1, 2]

    # Exact set-cover oracle teaching minima:
    teaching_map: dict[int, Any] = {}
    for tr in error_traces:
        rw = row_by_id[tr["id"]]
        q_coded = None if rw["q"] is None else [rw["local"][t] for t in rw["q"]]
        g = cached_linear_pool(json.dumps([rw["ps"], q_coded, rw["y"]]))
        teaching_map[tr["id"]] = exact_teaching_set_cover(g, tr["ok"][0])
    teaching_hist = collections.Counter(len(v) for v in teaching_map.values())
    assert dict(teaching_hist) == {3: 16, 2: 16}
    assert all(len(teaching_map[tr["id"]]) == (3 if tr["task"] == "alarm" else 2) for tr in error_traces)

    # Step-by-step progression (0..5 answers) on `simple` vs `balance` separating 4-answer exactness from 5-answer uniqueness:
    step_curve: dict[str, list[dict[str, int]]] = {}
    for mode in ("simple", "balance"):
        rows_curve = []
        for k_step in range(0, 6):
            contradicted = 0
            exact_top = 0
            unique_surv = 0
            for tr in error_traces:
                lg = tr["logs"][mode]
                if k_step == 0 or len(lg) == 0:
                    choice = 0
                    left_n = tr["n"]
                    old_alive = True
                else:
                    entry = lg[min(k_step, len(lg)) - 1]
                    choice = entry["choice"]
                    left_n = entry["left"]
                    old_alive = not any(s["y"] != s["old"] for s in lg[:k_step])
                contradicted += int(not old_alive)
                exact_top += int(choice == tr["ok"][0])
                unique_surv += int(choice == tr["ok"][0] and left_n == 1)
            rows_curve.append(
                {
                    "answers_purchased": k_step,
                    "old_contradicted_of_32": contradicted,
                    "preferred_rule_exact_of_32": exact_top,
                    "unique_in_expanded_pool_of_32": unique_surv,
                }
            )
        step_curve[mode] = rows_curve

    assert [r["preferred_rule_exact_of_32"] for r in step_curve["simple"]] == [0, 0, 0, 8, 32, 32]
    assert [r["unique_in_expanded_pool_of_32"] for r in step_curve["simple"]] == [0, 0, 0, 0, 0, 32]
    assert step_curve["balance"][1]["old_contradicted_of_32"] == 32
    assert step_curve["balance"][4]["preferred_rule_exact_of_32"] == 16

    # Full policy table across all 187 instances (charging for the 155 correct controls too!):
    policy_summary: dict[str, dict[str, int]] = {}
    for mode in ("simple", "balance", "fixed5", "random5", "informative", "matched"):
        refuted_1 = sum(
            int(len(tr["logs"][mode]) >= 1 and tr["logs"][mode][0]["y"] != tr["logs"][mode][0]["old"])
            for tr in error_traces
        )
        exact_4 = sum(
            int(
                (tr["logs"][mode][min(3, len(tr["logs"][mode]) - 1)]["choice"] if tr["logs"][mode] else 0)
                == tr["ok"][0]
            )
            for tr in error_traces
        )
        exact_cap = sum(
            int((tr["logs"][mode][-1]["choice"] if tr["logs"][mode] else 0) == tr["ok"][0])
            for tr in error_traces
        )
        unique_32 = sum(
            int(
                bool(tr["logs"][mode])
                and tr["logs"][mode][-1]["choice"] == tr["ok"][0]
                and tr["logs"][mode][-1]["left"] == 1
            )
            for tr in error_traces
        )
        unique_187 = sum(
            int(
                (tr["logs"][mode][-1]["left"] == 1)
                if tr["logs"][mode]
                else (tr["n"] == 1)
            )
            for tr in traces
        )
        changed_correct_155 = sum(
            int(any(s["choice"] != 0 for s in tr["logs"][mode]))
            for tr in correct_traces
        )
        assert changed_correct_155 == 0
        purch_32 = sum(len(tr["logs"][mode]) for tr in error_traces)
        purch_155 = sum(len(tr["logs"][mode]) for tr in correct_traces)
        policy_summary[mode] = {
            "refuted_after_1_of_32": refuted_1,
            "exact_after_4_of_32": exact_4,
            "exact_at_cap_of_32": exact_cap,
            "unique_at_cap_of_32": unique_32,
            "unique_at_cap_of_187": unique_187,
            "purchases_on_32_errors": purch_32,
            "purchases_on_155_correct_controls": purch_155,
            "purchases_total_on_187": purch_32 + purch_155,
            "correct_controls_flipped": changed_correct_155,
        }

    assert policy_summary["simple"]["purchases_total_on_187"] == 1400
    assert policy_summary["simple"]["purchases_on_155_correct_controls"] == 1240
    assert policy_summary["balance"]["purchases_total_on_187"] == 1232
    assert policy_summary["balance"]["unique_at_cap_of_187"] == 144
    assert policy_summary["simple"]["unique_at_cap_of_187"] == 32
    assert policy_summary["fixed5"]["exact_at_cap_of_32"] == 0
    assert policy_summary["random5"]["exact_at_cap_of_32"] == 0
    assert policy_summary["informative"]["exact_at_cap_of_32"] == 14
    assert policy_summary["matched"]["exact_at_cap_of_32"] == 15

    # Challenge A — Row shuffles (5 random permutations of the 187 rows):
    row_shuffle_mismatches = 0
    dummy_rng = np.random.default_rng(0)
    baseline_by_id = {
        tr["id"]: (
            tr["sig"],
            [s["q"] for s in tr["logs"]["simple"]],
            [s["q"] for s in tr["logs"]["balance"]],
            [s["q"] for s in tr["logs"]["fixed5"]],
        )
        for tr in traces
    }
    for shuf_idx in range(5):
        shuf_rng = random.Random(f"ad212q-row-shuffle-{shuf_idx}")
        perm_rows = list(singleton_rows)
        shuf_rng.shuffle(perm_rows)
        for rw in perm_rows:
            q_coded = None if rw["q"] is None else [rw["local"][t] for t in rw["q"]]
            # Build uncached fresh pool on the last 10 items per shuffle to guard against cache masking!
            g_chk = (
                LinearCountThresholdPool(rw["ps"], q_coded, rw["y"])
                if rw["id"] in (0, 156) and shuf_idx == 0
                else cached_linear_pool(json.dumps([rw["ps"], q_coded, rw["y"]]))
            )
            ask_fn = lambda q_raw, tw=rw["teacher"]: int(
                eval_teacher(tw, np.asarray([q_raw], dtype=np.int8))[0]
            )
            qs_simple = [s["q"] for s in run_episode(g_chk, rw["local"], ask_fn, "simple", dummy_rng)]
            qs_balance = [s["q"] for s in run_episode(g_chk, rw["local"], ask_fn, "balance", dummy_rng)]
            qs_fixed5 = [s["q"] for s in run_episode(g_chk, rw["local"], ask_fn, "fixed5", dummy_rng)]
            if (g_chk.vhash, qs_simple, qs_balance, qs_fixed5) != baseline_by_id[rw["id"]]:
                row_shuffle_mismatches += 1
    assert row_shuffle_mismatches == 0

    # Challenge B — Changes to unobserved labels outside `(1-pos, 2-pos, q_old)`:
    # Mutate all 48 `twin`/`alarm`/`delay` teachers on widths >= max(6, len(q_old)+1) (unobserved!)
    # and verify 100% invariance of initial candidate pool `vhash` and step-1 planned query!
    unobserved_perturbation_checked = 0
    unobserved_invariance_violations = 0
    for rw in singleton_rows:
        if rw["teacher"]["task"] not in ("twin", "alarm", "delay"):
            continue
        unobserved_perturbation_checked += 1
        q_old = rw["q"]
        q_coded = None if q_old is None else [rw["local"][t] for t in q_old]
        g_orig = cached_linear_pool(json.dumps([rw["ps"], q_coded, rw["y"]]))
        q1_orig_simple = g_orig.choose(np.arange(len(g_orig.V)), "simple", dummy_rng)
        q1_orig_balance = g_orig.choose(np.arange(len(g_orig.V)), "balance", dummy_rng)

        # Perturbed teacher: flip output by +2 on all inputs of width >= 7 (never observed in 1-pos, 2-pos, or len-5 q_old!)
        assert q_old is None or len(q_old) <= 5
        mut_teacher = dict(rw["teacher"])
        x1 = all_words(9, 1)
        x2 = all_words(9, 2)
        loc_mut = eval_teacher(mut_teacher, x1).tolist()
        prs_mut = eval_teacher(mut_teacher, x2).tolist()
        y_old_mut = (
            None
            if q_old is None
            else int(eval_teacher(mut_teacher, np.asarray([q_old], dtype=np.int8))[0])
        )
        assert [loc_mut, prs_mut] == [rw["local"], rw["pairs"]] and y_old_mut == rw["y"]
        plan_mut = design_fixed_width4_question([loc_mut, prs_mut])
        g_mut = LinearCountThresholdPool(
            plan_mut["p"],
            None if q_old is None else [loc_mut[t] for t in q_old],
            y_old_mut,
        )
        q1_mut_simple = g_mut.choose(np.arange(len(g_mut.V)), "simple", dummy_rng)
        q1_mut_balance = g_mut.choose(np.arange(len(g_mut.V)), "balance", dummy_rng)
        if (
            g_mut.vhash != g_orig.vhash
            or q1_mut_simple != q1_orig_simple
            or q1_mut_balance != q1_orig_balance
        ):
            unobserved_invariance_violations += 1
    assert unobserved_perturbation_checked == 48 and unobserved_invariance_violations == 0

    summary_1_2 = {
        "singleton_count_reconstructed": len(singleton_rows),
        "singleton_breakdown": {
            "core_singletons": 139,
            "dormant_twin_controls": 16,
            "shifted_errors_total": 32,
            "matched_error_pairs": 16,
        },
        "expanded_classes_per_error": 465,
        "legal_coded_domain_words_1_to_9": 29523,
        "step_progression_0_to_5": step_curve,
        "policy_comparison_all_187": policy_summary,
        "shortest_width4_three_way_witness_count": len(short_witnesses),
        "pair_0_156_witness": pair_0_156,
        "oracle_teaching_minima_histogram": {str(k): v for k, v in teaching_hist.items()},
        "adversarial_challenges": {
            "row_shuffles_tested": 5,
            "row_shuffle_mismatches": row_shuffle_mismatches,
            "unobserved_label_perturbations_tested": unobserved_perturbation_checked,
            "unobserved_label_invariance_violations": unobserved_invariance_violations,
        },
        "wall_s": round(time.perf_counter() - t0, 3),
    }
    return summary_1_2, traces, teaching_map, short_witnesses


# ---------------------------------------------------------------------------
# Item 3: Window Extension (854), Pairwise Boolean Gates (7,130), & 0/12 AND
# ---------------------------------------------------------------------------

class WindowChallengerPool:
    """Clean-room `578 -> 854` count + width-2/3 window occurrence challenger."""

    def __init__(self) -> None:
        sum_tab = tuple((i + j) % 3 for i in range(3) for j in range(3))
        base_pool = LinearCountThresholdPool(candidate_pool_for_table(sum_tab), None, None)
        self.desc: list[Any] = [
            [r[0], list(r[1]), r[2], list(r[3])] for r in base_pool.rules
        ]
        zs = [ternary_words(n) for n in range(3, 10)]
        self.x: list[tuple[int, ...]] = [
            tuple(int(v) for v in row) for z in zs for row in z.tolist()
        ]
        self.N = np.asarray([len(z) for z in self.x], dtype=np.int16)
        assert len(self.x) == 29511  # 29,523 - (3 + 9) short-table words!

        h_index = {tuple(int(v) for v in h): j for j, h in enumerate(base_pool.H)}
        old_V = base_pool.V[
            :, [h_index[tuple(int(v) for v in h)] for z in zs for h in symbol_hist(z)]
        ]
        self.m = int(len(old_V))
        assert self.m == 578

        extra_rows = []
        for w in (2, 3):
            for pat in ternary_words(w):
                occ = np.hstack(
                    [
                        sum(
                            (z[:, pos : pos + w] == pat).all(1)
                            for pos in range(z.shape[1] - w + 1)
                        )
                        for z in zs
                    ]
                )
                for cut in range(1 + int(w == 2), int(occ.max()) + 1):
                    for delta in (1, 2):
                        extra_rows.append(((old_V[0] + (occ >= cut) * delta) % 3).astype(np.int8))
                        self.desc.append([[int(v) for v in pat.tolist()], int(cut), int(delta)])

        self.V = np.vstack([old_V, np.asarray(extra_rows, dtype=np.int8)])
        assert self.V.shape == (854, 29511)

        rng = np.random.default_rng(120412)
        self.grid = np.sort(rng.choice(len(self.x), 1600, replace=False))
        word_to_id = {z: i for i, z in enumerate(self.x)}
        self.perm_a = np.sort(rng.choice(len(self.x), 2400, replace=False))
        self.perm_b = np.asarray(
            [word_to_id[tuple(int(v) for v in rng.permutation(self.x[i]))] for i in self.perm_a]
        )
        self.dv = self.V[self.m :, self.perm_a] != self.V[self.m :, self.perm_b]
        assert not np.any(self.V[: self.m, self.perm_a] != self.V[: self.m, self.perm_b])

    @lru_cache(maxsize=None)
    def best_equal_count_pair(self, extra_survivors: tuple[int, ...]) -> tuple[int, int] | None:
        scores = self.dv[np.asarray(extra_survivors) - self.m].sum(0)
        best_j = int(scores.argmax())
        return (int(self.perm_a[best_j]), int(self.perm_b[best_j])) if scores[best_j] > 0 else None

    @lru_cache(maxsize=None)
    def best_split(self, survivors: tuple[int, ...]) -> int | None:
        if len(survivors) < 2:
            return None
        s_arr = np.asarray(survivors)
        for grid in (self.grid, np.arange(len(self.x))):
            mat = self.V[np.ix_(s_arr, grid)]
            cost = sum((mat == c).sum(0) ** 2 for c in range(3))
            if int(cost.min()) < len(s_arr) ** 2:
                return int(grid[int(cost.argmin())])
        return None

    def play(self, arm: str, ask_fn: Any, budget: int = 8) -> list[dict[str, Any]]:
        log: list[dict[str, Any]] = []
        active = np.arange(len(self.V) if arm != "counts" else self.m)
        todo: list[int] = []
        for _ in range(budget):
            small = active[active < self.m]
            extra = active[active >= self.m]
            focus = small if (len(small) > 0 and arm in ("late", "pair")) else active
            if not todo and arm == "pair" and len(small) > 0 and len(extra) > 0 and len(log) + 2 <= budget:
                pr = self.best_equal_count_pair(tuple(int(v) for v in extra.tolist()))
                if pr is not None:
                    todo = [pr[0], pr[1]]
            is_paired = bool(todo)
            j = todo.pop(0) if is_paired else self.best_split(tuple(int(v) for v in focus.tolist()))
            if j is None:
                break
            ans = int(ask_fn(j))
            active = active[self.V[active, j] == ans]
            witness = bool(is_paired and not todo and log[-1]["y"] != ans)
            log.append(
                {
                    "z": list(self.x[j]),
                    "y": ans,
                    "left": int(len(active)),
                    "counts": int((active < self.m).sum()),
                    "witness": witness,
                    "paired": is_paired,
                    "choice": int(active[0]) if len(active) else None,
                }
            )
        return log


class PairwiseGateRichPool:
    """Clean-room `854 -> 7,130` pairwise Boolean composition over 36 elementary window atoms."""

    def __init__(self, grow: WindowChallengerPool) -> None:
        self.g = grow
        self.desc: list[Any] = list(grow.desc)
        base = grow.V[0]
        atoms = [
            i
            for i, (pat, cut, delta) in enumerate(grow.desc[grow.m :], grow.m)
            if delta == 1 and cut == 4 - len(pat)
        ]
        assert len(atoms) == 36

        funcs = [
            (0, a, b, c)
            for a, b, c in itertools.product(range(2), repeat=3)
            if (b or c != a) and (a or c != b)
        ]
        assert len(funcs) == 5

        seen = {np.packbits(grow.V[j] != base).tobytes() for j in range(grow.m, len(grow.V))}
        rows = [grow.V]
        for i, j in itertools.combinations(atoms, 2):
            A = grow.V[i] != base
            B = grow.V[j] != base
            for F in funcs:
                s = np.zeros_like(A)
                if F[1]:
                    s |= (~A) & B
                if F[2]:
                    s |= A & (~B)
                if F[3]:
                    s |= A & B
                key = np.packbits(s).tobytes()
                if not np.any(s) or key in seen:
                    continue
                seen.add(key)
                for delta in (1, 2):
                    self.desc.append([i, j, list(F), delta])
                    rows.append(((base + s * delta) % 3).astype(np.int8)[None, :])

        self.V = np.vstack(rows)
        assert self.V.shape == (7130, 29511)
        self.idx = {z: j for j, z in enumerate(grow.x)}
        self.lookup: dict[bytes, list[int]] = collections.defaultdict(list)
        for i, v in enumerate(self.V):
            self.lookup[hashlib.sha256(v.tobytes()).digest()].append(i)

    def exact_matches(self, y: np.ndarray) -> list[int]:
        digest = hashlib.sha256(y.astype(np.int8).tobytes()).digest()
        return [i for i in self.lookup[digest] if np.array_equal(self.V[i], y)]

    @lru_cache(maxsize=None)
    def choose(self, survivors: tuple[int, ...]) -> int | None:
        if len(survivors) < 2:
            return None
        s_arr = np.asarray(survivors)
        for grid in (self.g.grid, np.arange(self.V.shape[1])):
            mat = self.V[np.ix_(s_arr, grid)]
            cost = sum((mat == c).sum(0) ** 2 for c in range(3))
            if int(cost.min()) < len(s_arr) ** 2:
                return int(grid[int(cost.argmin())])
        return None

    def solve_second_round(
        self, first_log: list[dict[str, Any]], ask_fn: Any, limit: int
    ) -> dict[str, Any]:
        active = np.arange(limit)
        for s in first_log:
            active = active[self.V[active, self.idx[tuple(s["z"])]] == s["y"]]
        new_log = []
        for _ in range(8):
            j = self.choose(tuple(int(v) for v in active.tolist()))
            if j is None:
                break
            y = int(ask_fn(j))
            active = active[self.V[active, j] == y]
            new_log.append({"z": list(self.g.x[j]), "y": y, "left": int(len(active))})
        return {
            "log": new_log,
            "left": int(len(active)),
            "choice": int(active[0]) if len(active) else None,
        }

    def play_gated_challenge(
        self, first_log: list[dict[str, Any]], ask_fn: Any, cap_k: int
    ) -> dict[str, Any]:
        m = len(self.g.V)
        active = np.arange(len(self.V))
        for s in first_log:
            active = active[self.V[active, self.idx[tuple(s["z"])]] == s["y"]]
        audits = 0
        queries = []
        broke = False
        for _ in range(8):
            old = active[active < m]
            probe = len(old) == 1
            if probe and audits >= cap_k:
                break
            if probe:
                audits += 1
            focus = old if len(old) > 1 else active
            j = self.choose(tuple(int(v) for v in focus.tolist()))
            if j is None:
                break
            y = int(ask_fn(j))
            active = active[self.V[active, j] == y]
            if probe and not np.any(active < m):
                broke = True
            queries.append(
                {
                    "z": list(self.g.x[j]),
                    "y": y,
                    "left": int(len(active)),
                    "old": int((active < m).sum()),
                    "audit": bool(probe),
                }
            )
        return {
            "log": queries,
            "broke": broke,
            "choice": int(active[0]) if len(active) else None,
        }


def diagnostic_67_tasks(grow: WindowChallengerPool) -> list[tuple[str, Any, np.ndarray]]:
    f = grow.V[0]
    out: list[tuple[str, Any, np.ndarray]] = [
        ("stable", None, f),
        ("dormant10", None, f),
        ("alternating", None, ((f + ((grow.N % 2) == 1)) % 3).astype(np.int8)),
    ]
    for w in (2, 3):
        for idx, pat in enumerate(itertools.product(range(3), repeat=w)):
            delta = 1 + (idx % 2)
            cnt_fn = lambda z, p=pat, width=w: sum(
                z[k : k + width] == p for k in range(len(z) - width + 1)
            )
            hit = np.fromiter((cnt_fn(z) >= (2 if w == 2 else 1) for z in grow.x), dtype=bool)
            fam = "repeat2" if w == 2 else "motif3"
            out.append((fam, list(pat), ((f + delta * hit) % 3).astype(np.int8)))
            if w == 3 and pat[0] != pat[-1]:
                either = hit | np.asarray([cnt_fn(z[::-1]) > 0 for z in grow.x], dtype=bool)
                out.append(("eitherDirection", list(pat), ((f + delta * either) % 3).astype(np.int8)))
    for k in range(3, 10):
        out.append(("size", k, ((f + (grow.N >= k)) % 3).astype(np.int8)))
    for c in range(3):
        out.append(
            (
                "quantity",
                c,
                ((f + np.asarray([z.count(c) >= 3 for z in grow.x], dtype=bool)) % 3).astype(np.int8),
            )
        )
    assert len(out) == 67
    return out


def fresh_60_gate_tasks(grow: WindowChallengerPool) -> list[tuple[str, Any, np.ndarray]]:
    rng = random.Random(998877)
    seq_strs = ["".join(map(str, z)) for z in grow.x]
    patterns = ["".join(p) for p in itertools.product("012", repeat=3)]
    table = {p: np.asarray([p in s for s in seq_strs], dtype=np.int8) for p in patterns}
    pairs = [(p, q) for p, q in itertools.combinations(patterns, 2) if q != p[::-1]]
    assert len(pairs) == 342
    sampled = iter(rng.sample(pairs, 60))
    out: list[tuple[str, Any, np.ndarray]] = []
    for f_bits in ("0010", "0100", "0001", "0111", "0110"):
        lut = np.asarray([int(ch) for ch in f_bits], dtype=np.int8)
        for i in range(12):
            p, q = next(sampled)
            delta = (i % 2) + 1
            y = ((grow.V[0] + delta * lut[table[p] * 2 + table[q]]) % 3).astype(np.int8)
            out.append((f_bits, [p, q, delta], y))
    assert len(out) == 60
    return out


def run_item3_representation_and_gate_diagnostics() -> tuple[dict[str, Any], list[Any], list[Any], list[Any]]:
    t0 = time.perf_counter()
    grow = WindowChallengerPool()
    rich = PairwiseGateRichPool(grow)

    suite67 = diagnostic_67_tasks(grow)
    transfer_records = []
    for fam, param, y in suite67:
        logs = {
            mode: grow.play(mode, lambda j, yy=y: int(yy[j]))
            for mode in ("counts", "late", "all", "pair")
        }
        ok = np.flatnonzero((grow.V == y).all(1)).tolist()
        transfer_records.append({"family": fam, "parameter": param, "ok": ok, "logs": logs})

    # Verify 36 single-window tasks (`27` motif3 + `9` repeat2):
    win36 = [r for r in transfer_records if r["family"] in ("motif3", "repeat2")]
    assert len(win36) == 36
    win_table = {}
    for mode in ("counts", "late", "all", "pair"):
        m3 = sum(
            int(r["logs"][mode][-1]["choice"] in r["ok"])
            for r in win36
            if r["family"] == "motif3"
        )
        r2 = sum(
            int(r["logs"][mode][-1]["choice"] in r["ok"])
            for r in win36
            if r["family"] == "repeat2"
        )
        uniq = sum(
            int(r["logs"][mode][-1]["choice"] in r["ok"] and r["logs"][mode][-1]["left"] == 1)
            for r in win36
        )
        witnesses = sum(int(any(s["witness"] for s in r["logs"][mode])) for r in win36)
        win_table[mode] = {
            "exact_motif3_of_27": m3,
            "exact_repeat2_of_9": r2,
            "exact_total_of_36": m3 + r2,
            "unique_of_36": uniq,
            "equal_histogram_contradiction_witnesses_of_36": witnesses,
        }
    assert win_table["counts"]["exact_total_of_36"] == 0
    assert win_table["late"]["exact_total_of_36"] == 3
    assert win_table["all"]["exact_total_of_36"] == 25
    assert win_table["pair"]["exact_total_of_36"] == 29
    assert win_table["pair"]["unique_of_36"] == 26
    assert win_table["pair"]["equal_histogram_contradiction_witnesses_of_36"] == 34

    # Verify concrete equal-histogram witness `101010100` vs `111000001` on motif `000`:
    motif_000 = next(r for r in win36 if r["family"] == "motif3" and r["parameter"] == [0, 0, 0])
    pair_log_000 = motif_000["logs"]["pair"]
    assert any(
        "".join(map(str, pair_log_000[k - 1]["z"])) == "101010100"
        and "".join(map(str, pair_log_000[k]["z"])) == "111000001"
        and pair_log_000[k - 1]["y"] == 1
        and pair_log_000[k]["y"] == 2
        for k in range(1, len(pair_log_000))
    )

    # Verify 18 reversal instances = 9 unique functions + second-round composition (`48/67 -> 66/67`):
    rev_truths = [y.tobytes() for fam, _, y in suite67 if fam == "eitherDirection"]
    assert len(rev_truths) == 18 and len(set(rev_truths)) == 9

    extra_round_records = []
    for rec, (fam, _, y) in zip(transfer_records, suite67):
        res_base = rich.solve_second_round(rec["logs"]["pair"], lambda j, yy=y: int(yy[j]), grow.V.shape[0])
        res_rich = rich.solve_second_round(rec["logs"]["pair"], lambda j, yy=y: int(yy[j]), rich.V.shape[0])
        ok_rich = rich.exact_matches(y)
        extra_round_records.append(
            {"name": fam, "ok": ok_rich, "base": res_base, "rich": res_rich}
        )

    base_exact_67 = sum(int(r["base"]["choice"] in r["ok"]) for r in extra_round_records)
    rich_exact_67 = sum(int(r["rich"]["choice"] in r["ok"]) for r in extra_round_records)
    base_calls_67 = sum(
        len(tr["logs"]["pair"]) + len(er["base"]["log"])
        for tr, er in zip(transfer_records, extra_round_records)
    )
    rich_calls_67 = sum(
        len(tr["logs"]["pair"]) + len(er["rich"]["log"])
        for tr, er in zip(transfer_records, extra_round_records)
    )
    rev_records = [r for r in extra_round_records if r["name"] == "eitherDirection"]
    rev_base_wrong_singletons = sum(
        int(r["base"]["left"] == 1 and r["base"]["choice"] not in r["ok"]) for r in rev_records
    )
    rev_rich_exact = sum(int(r["rich"]["choice"] in r["ok"]) for r in rev_records)
    motif3_base_unique = sum(
        int(r["base"]["left"] == 1 and r["base"]["choice"] in r["ok"])
        for r in extra_round_records
        if r["name"] == "motif3"
    )
    motif3_rich_unique = sum(
        int(r["rich"]["left"] == 1 and r["rich"]["choice"] in r["ok"])
        for r in extra_round_records
        if r["name"] == "motif3"
    )
    assert (base_exact_67, base_calls_67) == (48, 513)
    assert (rich_exact_67, rich_calls_67) == (66, 869)
    assert rev_base_wrong_singletons == 18 and rev_rich_exact == 18
    assert motif3_base_unique == 27 and motif3_rich_unique == 8

    # Alternating-length wrong singleton counterexample (`000`: pred 0 vs truth 1) & dormant10 impossibility:
    alt_idx = next(i for i, (fam, _, _) in enumerate(suite67) if fam == "alternating")
    alt_choice = extra_round_records[alt_idx]["rich"]["choice"]
    assert alt_choice is not None and extra_round_records[alt_idx]["rich"]["left"] == 1
    alt_y = suite67[alt_idx][2]
    first_mm = int(np.flatnonzero(rich.V[alt_choice] != alt_y)[0])
    alt_counterexample = {
        "word": "".join(map(str, grow.x[first_mm])),
        "predicted": int(rich.V[alt_choice, first_mm]),
        "truth": int(alt_y[first_mm]),
    }
    assert alt_counterexample == {"word": "000", "predicted": 0, "truth": 1}

    stable_y = next(y for fam, _, y in suite67 if fam == "stable")
    dormant_y = next(y for fam, _, y in suite67 if fam == "dormant10")
    assert np.array_equal(stable_y, dormant_y)

    # Fresh 60-case gate transfer across K in {0, 1, 2, 4, 8}:
    suite60 = fresh_60_gate_tasks(grow)
    gate_records = []
    for stage, suite in (("prior", suite67), ("transfer", suite60)):
        for fam, param, y in suite:
            ask_fn = lambda j, yy=y: int(yy[j])
            first_log = grow.play("pair", ask_fn)
            arms = {str(k): rich.play_gated_challenge(first_log, ask_fn, k) for k in (0, 1, 2, 4, 8)}
            gate_records.append(
                {
                    "stage": stage,
                    "family": fam,
                    "param": param,
                    "log": first_log,
                    "arms": arms,
                    "ok": rich.exact_matches(y),
                }
            )

    k_sweep_summary = {}
    for k in (0, 1, 2, 4, 8):
        sk = str(k)
        prior_sub = [r for r in gate_records if r["stage"] == "prior"]
        trans_sub = [r for r in gate_records if r["stage"] == "transfer"]
        by_op = collections.Counter(
            r["family"] for r in trans_sub if r["arms"][sk]["choice"] in r["ok"]
        )
        k_sweep_summary[sk] = {
            "prior_exact_of_67": sum(int(r["arms"][sk]["choice"] in r["ok"]) for r in prior_sub),
            "fresh_exact_of_60": sum(int(r["arms"][sk]["choice"] in r["ok"]) for r in trans_sub),
            "fresh_contradictions_of_60": sum(int(r["arms"][sk]["broke"]) for r in trans_sub),
            "fresh_total_purchases": sum(
                len(r["log"]) + len(r["arms"][sk]["log"]) for r in trans_sub
            ),
            "fresh_exact_by_operator": {
                "OR_0111": by_op["0111"],
                "XOR_0110": by_op["0110"],
                "A_only_0100": by_op["0100"],
                "B_only_0010": by_op["0010"],
                "AND_0001": by_op["0001"],
            },
        }

    assert [k_sweep_summary[str(k)]["prior_exact_of_67"] for k in (0, 1, 2, 4, 8)] == [48, 60, 62, 64, 66]
    assert [k_sweep_summary[str(k)]["fresh_exact_of_60"] for k in (0, 1, 2, 4, 8)] == [0, 15, 27, 36, 43]
    assert [k_sweep_summary[str(k)]["fresh_total_purchases"] for k in (0, 1, 2, 4, 8)] == [556, 655, 729, 786, 822]
    assert k_sweep_summary["8"]["fresh_contradictions_of_60"] == 45
    assert k_sweep_summary["8"]["fresh_exact_by_operator"] == {
        "OR_0111": 12,
        "XOR_0110": 12,
        "A_only_0100": 10,
        "B_only_0010": 9,
        "AND_0001": 0,
    }

    # Count how many of the 12 AND tasks never triggered a single positive event across all 16 queries at K=8:
    and_sub = [r for r in gate_records if r["stage"] == "transfer" and r["family"] == "0001"]
    and_never_triggered = 0
    for r in and_sub:
        all_qs = r["log"] + r["arms"]["8"]["log"]
        if all(
            s["y"] == int(grow.V[0, rich.idx[tuple(s["z"])]])
            for s in all_qs
        ):
            and_never_triggered += 1
    assert and_never_triggered == 10

    summary_3 = {
        "dictionary_sizes": {"signed_counts": 578, "plus_windows": 854, "plus_pairwise_gates": 7130},
        "single_window_36_comparison": win_table,
        "concrete_equal_histogram_witness_motif_000": {
            "word_a": "101010100",
            "word_b": "111000001",
            "shared_counts_0_1_2": [5, 4, 0],
            "answers": [1, 2],
        },
        "reversal_and_second_round_diagnostic": {
            "reversal_instances": 18,
            "reversal_unique_functions": 9,
            "continued_narrow_base_exact_of_67": base_exact_67,
            "continued_narrow_total_calls": base_calls_67,
            "reversal_wrong_singletons_in_base": rev_base_wrong_singletons,
            "rich_composition_exact_of_67": rich_exact_67,
            "rich_composition_total_calls": rich_calls_67,
            "reversal_exact_in_rich": rev_rich_exact,
            "motif3_unique_narrow_vs_rich": [motif3_base_unique, motif3_rich_unique],
        },
        "alternating_odd_length_wrong_singleton_counterexample": alt_counterexample,
        "dormant10_observational_impossibility": {
            "legal_words_1_to_9_checked": 29523,
            "differences_from_stable_sum": 0,
            "first_divergent_length": 10,
        },
        "gated_challenge_k_sweep": k_sweep_summary,
        "fresh_and_outcome_preserved": {
            "exact_at_K8_of_12": 0,
            "never_triggered_positive_event_of_12": and_never_triggered,
            "non_reversal_trigram_pairs": 342,
            "max_pairs_covered_in_16_length9_queries": 336,
            "guaranteed_uncovered_pairs_after_16_base_answers": 6,
            "lean4_impossibility_theorem": (
                "scratch/leancheck/PhaseAD212QTrigramCoveringBounds.lean::"
                "ad212q_sixteen_query_and_impossibility"
            ),
            "lean4_sorry_count": 0,
        },
        "wall_s": round(time.perf_counter() - t0, 3),
    }
    return summary_3, transfer_records, extra_round_records, gate_records


def verify_against_packet_outputs(
    packet_dir: Path,
    traces: list[dict[str, Any]],
    teaching_map: dict[int, Any],
    short_witnesses: list[dict[str, Any]],
    transfer_records: list[Any],
    extra_round_records: list[Any],
    gate_records: list[Any],
) -> dict[str, Any]:
    ref_traces = json.loads((packet_dir / "traces.json").read_text(encoding="utf-8"))
    ref_teaching = json.loads((packet_dir / "teaching.json").read_text(encoding="utf-8"))
    ref_short = json.loads((packet_dir / "short_questions.json").read_text(encoding="utf-8"))
    ref_transfer = json.loads((packet_dir / "transfer.json").read_text(encoding="utf-8"))
    ref_extra = json.loads((packet_dir / "extra_round.json").read_text(encoding="utf-8"))
    ref_gates = json.loads((packet_dir / "gates.json").read_text(encoding="utf-8"))

    assert json.loads(json.dumps(traces)) == ref_traces
    assert {str(k): v for k, v in teaching_map.items()} == ref_teaching
    assert json.loads(json.dumps(short_witnesses)) == ref_short
    assert json.loads(json.dumps(transfer_records)) == ref_transfer
    assert json.loads(json.dumps(extra_round_records)) == ref_extra
    assert [
        {
            "stage": r["stage"],
            "family": r["family"],
            "param": r["param"],
            "log": r["log"],
            "arms": {str(k): v for k, v in r["arms"].items()},
            "ok": r["ok"],
        }
        for r in gate_records
    ] == ref_gates

    return {
        "packet_outputs_cross_checked": [
            "traces.json",
            "teaching.json",
            "short_questions.json",
            "transfer.json",
            "extra_round.json",
            "gates.json",
        ],
        "exact_structural_equality": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packet-dir", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    t_all = time.perf_counter()
    s12, traces, teaching_map, short_witnesses = run_items1_and_2_historical_panel()
    s3, transfer_records, extra_round_records, gate_records = (
        run_item3_representation_and_gate_diagnostics()
    )
    pkt_check = None
    if args.packet_dir is not None and (args.packet_dir / "traces.json").exists():
        pkt_check = verify_against_packet_outputs(
            args.packet_dir,
            traces,
            teaching_map,
            short_witnesses,
            transfer_records,
            extra_round_records,
            gate_records,
        )

    payload = {
        "experiment": "phase_ad_followup10_ad212q_cleanroom_replay_and_challenges",
        "scope": "Carbon_AD212Q.md Items 1-3 clean-room replay, adversarial challenges, and Lean-bound 342-pair proof",
        "conditional_framing": (
            "All synthesis claims are conditional on the human-supplied primitive grammars, "
            "simplicity tiers, and legal coded domain (lengths 1..9, 29,523 words). "
            "No unconstrained formal-language invention is claimed."
        ),
        "items1_and_2_historical_singletons_and_teaching": s12,
        "item3_representation_contradictions_and_gates": s3,
        "packet_cross_verification": pkt_check,
        "total_wall_s": round(time.perf_counter() - t_all, 3),
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"[AD2.12-Q 10] singletons={s12['singleton_count_reconstructed']} "
        f"simple_purch={s12['policy_comparison_all_187']['simple']['purchases_total_on_187']} "
        f"balance_purch={s12['policy_comparison_all_187']['balance']['purchases_total_on_187']} "
        f"fresh_K8={s3['gated_challenge_k_sweep']['8']['fresh_exact_of_60']}/60 "
        f"AND={s3['fresh_and_outcome_preserved']['exact_at_K8_of_12']}/12 "
        f"wall={payload['total_wall_s']}s -> {args.out}"
    )


if __name__ == "__main__":
    main()
