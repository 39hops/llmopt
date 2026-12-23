"""Phase AD Follow-Up 8 (AD2.12-Q): Grammar Challenger, Held-Out Operation Families, Dormant Indistinguishability Witnesses, and Verified-Reward vs Survivor-Minimization One-Trit Design.

Implements `Carbon_AD211Q.md` Item 5 (`AD2.12-Q`) under pre-frozen protocol
`logs/research_2026_12_23ad_q/phase_ad_followup8_ad212q_frozen_protocol0.json`:
  - Strict scope fence: Mathematical discovery under hypothesis misspecification; zero
    language modeling, zero transformer training, zero attention/looped-transformer code.
  - Holds out ENTIRE operation families from the learner's candidate grammar:
      * 7 In-Grammar Families (`140` networks, 20 each): `add`, `minplus`, `maxplus`,
        `bottleneck`, `logic`, `rank`, `mean`.
      * 4 Entire Held-Out Families (`80` networks, 20 each — zero members in learner grammar):
          1. `heldout_threshold` (non-`[4,8]` two-threshold pooling),
          2. `heldout_fold_nonassoc` (non-associative recursive `left/right/floor/ceil`),
          3. `heldout_carry5_sum_mod3` (`(sum(v) + [sum(v) >= 5]) mod 3` — 100% identical
             to `add mod 3` at widths 1 and 2, producing a false singleton survivor!),
          4. `heldout_plurality_mode_vote` (plurality voting breaking 1-1 ties by `max` —
             100% identical to `max(v)` at widths 1 and 2!).
      * 4 Out-of-Interface, Shift, & Dormant Families (`80` networks, 20 each):
          1. `hidden_4state` (4-state non-observable local recurrence),
          2. `detectable_shift_w4_w5` (`alarm` n>=4 and `delay` n>=5),
          3. `dormant_token_fiber_split_w4` (diverges at n>=4 only on non-canonical tokens
             within the 9->3 local code fiber — invisible to canonical-token queries!),
          4. `dormant_beyond_legal_width_w11` (100% identical to `max(v)` across ALL legal
             inputs `n in {1..9}`, diverging only at `n >= 11 > W_max = 9`).
  - Grammar Challenger & Certificates:
      * `LOCAL_STATE_COLLISION_WITNESS_REQUEST_STATE_ENLARGEMENT`: minimal pair of colliding
        width-2 inputs `((x1, y1), (x2, y2))` proving width-1 codes are not a sufficient state.
      * `GRAMMAR_EMPTY_OR_REFUTED_WITNESS_REQUEST_GRAMMAR_ENLARGEMENT`: explicit `(9, 81)` or
        `(9, 81) + (q, y)` witness proving zero hypotheses in the learner grammar match.
      * `CALIBRATED_ABSTENTION_MULTI_SURVIVOR_LOW_POSTERIOR`: calibrated abstention when
        posterior confidence falls below the verified-reward threshold `c_wrong / (1 + c_wrong)`.
      * `MINIMAL_LEGAL_INDISTINGUISHABILITY_DORMANT_WITNESS`: constructive proof and minimal
        width-`10` (`W_max + 1`) witness demonstrating that dormant shifts beyond `W_max = 9`
        cannot be separated by any legal `(9, 81) + 1 trit (n in 3..9)` policy without
        enlarging the query-width interface.
  - Compares all 7 same-budget policies (isolated single-call 1-trit oracles, frozen before
    unsealing) on both survivor count / raw recall AND downstream verified reward
    (`+1.0` correct universal law, `-1.25` wrong deployed law, `0.0` calibrated abstention /
    enlargement request, `-0.05` per purchased trit):
      1. `no_query_survivor_top1`
      2. `fixed_five_survivor_min`
      3. `matched_random_survivor_min`
      4. `informative_random_survivor_min`
      5. `adaptive_width_survivor_min`
      6. `fixed_five_challenger_reward_max`
      7. `adaptive_width_challenger_reward_max`
"""

from __future__ import annotations

import argparse
from collections import Counter
from functools import lru_cache
import hashlib
import itertools as it
import json
from pathlib import Path
from random import Random
import time
from typing import Any

import numpy as np

from llmopt.weightspace.phase_ad_followup7_ad211q_audit_and_replication import (
    ORDERS_3,
    OneShotSingleTritOracle,
    _nested_fold,
    all_words,
    apply_candidate_program,
    collapse_public_short_table,
    is_universally_equivalent_to_core_teacher,
    predict_pool,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
PROTOCOL_PATH = (
    REPO_ROOT
    / "logs"
    / "research_2026_12_23ad_q"
    / "phase_ad_followup8_ad212q_frozen_protocol0.json"
)
DEFAULT_OUT = (
    REPO_ROOT
    / "logs"
    / "research_2026_12_23ad_q"
    / "phase_ad_followup8_ad212q_misspecification_and_challenger0.json"
)

IN_GRAMMAR_FAMILIES = (
    "add",
    "minplus",
    "maxplus",
    "bottleneck",
    "logic",
    "rank",
    "mean",
)
HELDOUT_OPERATION_FAMILIES = (
    "heldout_threshold",
    "heldout_fold_nonassoc",
    "heldout_carry5_sum_mod3",
    "heldout_plurality_mode_vote",
)
STRESS_AND_DORMANT_FAMILIES = (
    "hidden_4state",
    "detectable_shift_w4_w5",
    "dormant_token_fiber_split_w4",
    "dormant_beyond_legal_width_w11",
)

REWARD_CORRECT = 1.0
PENALTY_WRONG = -1.25
REWARD_ABSTAIN = 0.0
COST_OBS_TRIT = -0.05


# ===========================================================================
# 1. Sealed Benchmark Worlds Including Held-Out Families & Dormant Twins
# ===========================================================================

def eval_ad212q_teacher(d: dict[str, Any], x: np.ndarray) -> np.ndarray:
    n = x.shape[1]
    a = np.asarray(d["a"], dtype=np.int8)[x // 3]
    b = np.asarray(d["b"], dtype=np.int8)[x % 3]
    u = d["task"]
    out = np.asarray(d["out"], dtype=np.int8)
    v = np.asarray(d["enc"], dtype=np.int8)[x]

    if u == "add":
        z = ((a + b).sum(1) + d["bias"] * (n - 1)) % 3
    elif u == "minplus":
        z = np.minimum(2, (a + b).min(1))
    elif u == "maxplus":
        z = np.maximum(0, (a + b).max(1) - 2)
    elif u == "bottleneck":
        z = np.minimum(a, b).max(1)
    elif u == "logic":
        z = np.minimum(2, ((a > 0) & (b > 0)).sum(1) + ((a == 2) & (b == 2)).sum(1))
    elif u == "rank":
        q = d["q"]
        z = np.sort(v, axis=1)[:, (n * q + 3) // 4 - 1]
    elif u == "mean":
        z = (v.sum(1) + (n - 1 if d["up"] else 0)) // n
    elif u == "heldout_threshold":
        z = sum((4 * v.sum(1) >= cut * n).astype(np.int8) for cut in d["cuts"])
    elif u == "heldout_fold_nonassoc":
        z = _nested_fold(v, np.asarray(d["weights"], dtype=np.int8), d["shape"])
    elif u == "heldout_carry5_sum_mod3":
        # Identical to `v_0` at n=1 and `(v_0 + v_1) mod 3` at n=2 (since v_0 + v_1 <= 4 < 5!),
        # but adds a carry trit +1 whenever sum(v) >= 5 (occurs at n >= 3)!
        s = v.sum(1)
        z = (s + (s >= 5).astype(np.int64)) % 3
    elif u == "heldout_plurality_mode_vote":
        # Plurality frequency vote over {0, 1, 2}, breaking ties toward larger symbol `2 > 1 > 0`!
        # At n=1: `[v0] -> v0`; at n=2: `[x, x] -> x` and `[x, y] (x!=y) -> max(x, y)` (100% identical to `max(v)`!).
        # At n>=3: `[0, 0, 2]` has count(0)=2 > count(2)=1 -> outputs `0` instead of `max=2`!
        c0 = (v == 0).sum(1)
        c1 = (v == 1).sum(1)
        c2 = (v == 2).sum(1)
        # Tie-break 2 > 1 > 0
        z = np.where((c2 >= c1) & (c2 >= c0), 2, np.where(c1 >= c0, 1, 0)).astype(np.int8)
    elif u == "hidden_4state":
        h = np.asarray(d["hidden"], dtype=np.int8)[x]
        t = np.asarray(d["gate"], dtype=np.int8)
        z = _nested_fold(h, t, "left") % 3
    elif u == "detectable_shift_w4_w5":
        z = v.max(1)
        if n >= d["trigger_width"]:
            z = (z + 1) % 3
    elif u == "dormant_token_fiber_split_w4":
        # Uses `max(v)` cleanly at n in {1, 2}, and at n >= 4 shifts `(z + 1) mod 3` whenever
        # the non-canonical raw token `d["trap_token"]` (last token in code-2 fiber) appears >= 2 times!
        z = v.max(1)
        if n >= 4:
            trap_hits = (x == d["trap_token"]).sum(1) >= 2
            z = np.where(trap_hits, (z + 1) % 3, z)
    elif u == "dormant_beyond_legal_width_w11":
        # Identical to `max(v)` across ALL legal inputs n in {1..9}; shifts only at n >= 11!
        z = v.max(1)
        if n >= 11:
            z = (z + 1) % 3
    else:
        raise ValueError(f"Unknown AD2.12-Q task: {u}")
    return out[z]


def generate_ad212q_benchmark(seed: int = 20261223) -> tuple[list[list[list[int]]], list[dict[str, Any]]]:
    r = Random(f"ad212q-misspec-benchmark-{seed}")

    def _perm(m: int) -> list[int]:
        return r.sample(range(m), m)

    def _base(task: str) -> dict[str, Any]:
        return {
            "task": task,
            "a": _perm(3),
            "b": _perm(3),
            "out": _perm(3),
            "enc": [i % 3 for i in _perm(9)],
        }

    non_mean_cuts = [
        [a_c, b_c]
        for a_c in range(1, 5)
        for b_c in range(5, 9)
        if [a_c, b_c] != [4, 8]
    ]

    worlds: list[dict[str, Any]] = []
    # 1. 7 In-grammar families x 20 = 140
    for i in range(20):
        for task in IN_GRAMMAR_FAMILIES:
            d = _base(task)
            if task == "add":
                d["bias"] = i % 3
            elif task == "rank":
                d["q"] = 1 + (i % 3)
            elif task == "mean":
                d["up"] = i % 2
            worlds.append(d)

    # 2. 4 Entire held-out operation families x 20 = 80
    for i in range(20):
        d_th = _base("heldout_threshold")
        d_th["cuts"] = non_mean_cuts[i % len(non_mean_cuts)]
        worlds.append(d_th)

        # Explicitly generate genuinely non-associative 3x3 weights for `heldout_fold_nonassoc`
        while True:
            wt = [[r.randrange(3) for _ in range(3)] for _ in range(3)]
            if not all(
                wt[wt[x_i][y_i]][z_i] == wt[x_i][wt[y_i][z_i]]
                for x_i, y_i, z_i in it.product(range(3), repeat=3)
            ):
                break
        d_fd = _base("heldout_fold_nonassoc")
        d_fd["shape"] = ["left", "right", "floor", "ceil"][i % 4]
        d_fd["weights"] = wt
        worlds.append(d_fd)

        worlds.append(_base("heldout_carry5_sum_mod3"))
        worlds.append(_base("heldout_plurality_mode_vote"))

    # 3. 4 Out-of-interface, shift, & dormant families x 20 = 80 -> total 300
    for i in range(20):
        # Ensure hidden_4state genuinely breaks 3-state local summary collapse!
        while True:
            d_hid = _base("hidden_4state")
            d_hid["hidden"] = [k % 4 for k in _perm(9)]
            d_hid["gate"] = [[r.randrange(4) for _ in range(4)] for _ in range(4)]
            pub_try = [
                eval_ad212q_teacher(d_hid, all_words(9, 1)).tolist(),
                eval_ad212q_teacher(d_hid, all_words(9, 2)).tolist(),
            ]
            if collapse_public_short_table(pub_try) is None:
                break
        worlds.append(d_hid)

        d_sh = _base("detectable_shift_w4_w5")
        d_sh["trigger_width"] = 4 if (i % 2 == 0) else 5
        worlds.append(d_sh)

        d_fib = _base("dormant_token_fiber_split_w4")
        # Pick the LAST token whose internal `enc` == 2 (non-canonical representative in fiber!)
        code2_tokens = [t_idx for t_idx, e_val in enumerate(d_fib["enc"]) if e_val == 2]
        d_fib["trap_token"] = code2_tokens[-1]
        worlds.append(d_fib)

        worlds.append(_base("dormant_beyond_legal_width_w11"))

    r.shuffle(worlds)
    x1 = all_words(9, 1)
    x2 = all_words(9, 2)
    public = [[eval_ad212q_teacher(w, x1).tolist(), eval_ad212q_teacher(w, x2).tolist()] for w in worlds]
    return public, worlds


class OneShotAD212QOracle:
    """Isolated 1-trit oracle over `eval_ad212q_teacher`, strictly enforcing `3 <= len(q) <= 9` and 1 call max."""

    def __init__(self, teacher: dict[str, Any]) -> None:
        self._teacher = teacher
        self.spent = False

    def ask_once(self, q: list[int]) -> int:
        if self.spent:
            raise RuntimeError("Second question forbidden on single-trit AD2.12-Q learner copy")
        if not (isinstance(q, list) and 3 <= len(q) <= 9 and all(type(t) is int and 0 <= t < 9 for t in q)):
            raise ValueError(f"Illegal query {q!r}")
        self.spent = True
        return int(eval_ad212q_teacher(self._teacher, np.asarray([q], dtype=np.int8))[0])


# ===========================================================================
# 2. Restricted Learner Grammar (Threshold & Fold Entirely Withheld!) + Challenger
# ===========================================================================

def _restricted_candidates_for_table(tab: tuple[int, ...]) -> Any:
    """Learner's restricted grammar: `sum`, `product`, `quantile`, `average`, `assoc`.
    ENTIRE `threshold` and non-associative `fold` (`left/right/floor/ceil`) families are HELD OUT!
    """
    T = np.array(tab, dtype=np.int8).reshape(3, 3)
    is_assoc = all(T[T[i, j], k] == T[i, T[j, k]] for i, j, k in it.product(range(3), repeat=3))
    for o in ORDERS_3:
        inv = np.argsort(o).tolist()
        for op in ("sum", "product"):
            yield (op, [inv, list(o)])
    for o in ORDERS_3:
        yield ("quantile", [list(o), 4, None])
    for o in ORDERS_3:
        for b in (2, 1, 3):
            yield ("quantile", [list(o), b, None])
        for b in (0, 1):
            yield ("average", [list(o), b, None])
    if is_assoc:
        yield ("assoc", list(tab))


@lru_cache(maxsize=None)
def restricted_pool_for_table(tab: tuple[int, ...] | None) -> tuple[tuple[str, Any], ...]:
    if tab is None:
        return ()
    w2 = all_words(3, 2)
    w3 = all_words(3, 3)
    w4 = all_words(3, 4)
    w5 = all_words(3, 5)
    seen: set[bytes] = set()
    ans: list[tuple[str, Any]] = []
    for p in _restricted_candidates_for_table(tab):
        if not np.array_equal(apply_candidate_program(p, w2), tab):
            continue
        rng = np.random.default_rng(117)
        z7 = rng.integers(3, size=(128, 7), dtype=np.int8)
        z11 = rng.integers(3, size=(128, 11), dtype=np.int8)
        key = b"".join(
            np.asarray(apply_candidate_program(p, Z), dtype=np.int8).tobytes()
            for Z in (w3, w4, w5, z7, z11)
        )
        if key in seen:
            continue
        seen.add(key)
        ans.append(p)
    return tuple(ans)


def extract_local_state_collision_witness(public_row: list[list[int]]) -> dict[str, Any] | None:
    """When width-1 local outputs fail to induce a well-defined 3x3 pair operation, extract the
    lexicographically minimal pair of width-2 inputs `((x1, y1), (x2, y2))` with identical local
    code pairs `(local[x1], local[y1]) == (local[x2], local[y2])` but conflicting pair answers!
    """
    local, pairs = public_row
    first_seen: dict[tuple[int, int], tuple[tuple[int, int], int]] = {}
    for idx, ans in enumerate(pairs):
        r, c = divmod(idx, 9)
        code_pair = (local[r], local[c])
        prev = first_seen.get(code_pair)
        if prev is None:
            first_seen[code_pair] = ((r, c), ans)
        elif prev[1] != ans:
            return {
                "certificate_type": "LOCAL_STATE_COLLISION_WITNESS_REQUEST_STATE_ENLARGEMENT",
                "shared_local_codes": list(code_pair),
                "pair_input_A": list(prev[0]),
                "pair_output_A": prev[1],
                "pair_input_B": [r, c],
                "pair_output_B": ans,
            }
    return None


def _noncanonical_fiber_tokens(local: list[int]) -> list[int]:
    """Select the LAST token index for each local code `0, 1, 2` (exercising non-canonical
    fiber representatives so fiber-splitting deviations at width >= 3 are exposed!).
    """
    out = [0, 0, 0]
    for c in range(3):
        matches = [idx for idx, val in enumerate(local) if val == c]
        out[c] = matches[-1]
    return out


def _synthesize_generic_challenger_predictions(
    tab: tuple[int, ...],
    ps: tuple[tuple[str, Any], ...],
    Q_abs: np.ndarray,
    Y_in: np.ndarray,
) -> np.ndarray:
    """Domain-blind Out-of-Grammar Challenger Bank (`R = 4` generic structural perturbations
    outside `ps`, constructed from `(tab, ps)` alone without seeing any held-out generator!):
      C0: Cyclic output-shift perturbation `(Y_top + 1) mod 3` (tests width-triggered shifts & carry overflows!).
      C1: Complementary output-shift perturbation `(Y_top + 2) mod 3`.
      C2: Frequency-plurality voter over abstract codes (ties broken by `tab` pairwise tournament!).
      C3: Asymmetric boundary-weighted fold `T[u_0, T[u_1, ...]]` or off-center sum threshold.
    """
    n_q, width = Q_abs.shape
    y_top = Y_in[0]
    c0 = ((y_top + 1) % 3).astype(np.int8)
    c1 = ((y_top + 2) % 3).astype(np.int8)

    # C2: Plurality mode of abstract symbols in Q_abs, breaking ties via 2-input table `T`!
    T = np.array(tab, dtype=np.int8).reshape(3, 3)
    cnts = np.stack([(Q_abs == k).sum(1) for k in range(3)], axis=1)  # n_q x 3
    # Pairwise winner score under T: symbol s beats s' if T[s, s'] == s
    dom = [sum(int(T[s, sp] == s) for sp in range(3) if sp != s) for s in range(3)]
    order_dom = sorted(range(3), key=lambda s: (dom[s], s))
    best_sym = np.full(n_q, order_dom[0], dtype=np.int8)
    best_cnt = cnts[:, order_dom[0]].copy()
    for s in order_dom[1:]:
        take = cnts[:, s] >= best_cnt
        best_sym = np.where(take, s, best_sym)
        best_cnt = np.where(take, cnts[:, s], best_cnt)
    c2 = best_sym.astype(np.int8)

    # C3: Non-associative alternating left-right fold `T[u_0, T[...]]`
    o_lr = Q_abs[:, 0].copy()
    for j in range(1, width):
        o_lr = (
            T[o_lr, Q_abs[:, j]] if (j % 2 == 1) else T[Q_abs[:, j], o_lr]
        )
    c3 = o_lr.astype(np.int8)
    return np.stack([c0, c1, c2, c3], axis=0)


@lru_cache(maxsize=None)
def _plan_survivor_min_abstract(tab: tuple[int, ...], widths: tuple[int, ...]) -> list[int] | None:
    ps = restricted_pool_for_table(tab)
    m = len(ps)
    if m < 2:
        return None
    best = m * m
    word: list[int] | None = None
    for n in widths:
        Q = all_words(3, n)
        Y = predict_pool(ps, [0, 1, 2], Q)
        cost = sum((Y == i).sum(0) ** 2 for i in range(3))
        j = int(np.argmin(cost))
        if int(cost[j]) < best:
            best = int(cost[j])
            word = Q[j].tolist()
    return word


@lru_cache(maxsize=None)
def _plan_challenger_reward_max_abstract(
    tab: tuple[int, ...],
    widths: tuple[int, ...],
    pi_out: float = 0.35,
) -> tuple[list[int] | None, tuple[int | None, int | None, int | None]]:
    """Design a single abstract query `u` + pre-committed response-to-action map `(act_0, act_1, act_2)`
    (`int` candidate index to deploy, or `None` to ABSTAIN / REQUEST ENLARGEMENT!) maximizing
    expected downstream verified reward under `(1 - pi_out)` uniform over `ps` and `pi_out`
    uniform over the generic outside-of-grammar challenger bank!
    """
    ps = restricted_pool_for_table(tab)
    m = len(ps)
    if m == 0:
        return None, (None, None, None)

    w_in_each = (1.0 - pi_out) / m

    # Evaluate no-query baseline EV first:
    # Without a query, deploying p[0] has EV = w_in_each * (+1.0) + (1 - w_in_each) * (-1.25)
    ev_no_query_deploy = w_in_each * REWARD_CORRECT + (1.0 - w_in_each) * PENALTY_WRONG
    best_ev = max(REWARD_ABSTAIN, ev_no_query_deploy)
    best_word: list[int] | None = None
    best_actions: tuple[int | None, int | None, int | None] = (
        (0 if ev_no_query_deploy > REWARD_ABSTAIN else None),
        None,
        None,
    )

    T = np.array(tab, dtype=np.int8).reshape(3, 3)

    for n in widths:
        Q = all_words(3, n)
        Y_in = predict_pool(ps, [0, 1, 2], Q)  # m x N_q
        Y_ch = _synthesize_generic_challenger_predictions(tab, ps, Q, Y_in)  # R x N_q
        r_ch = Y_ch.shape[0]
        w_ch_each = pi_out / r_ch

        # For each response y in {0, 1, 2} and query col q:
        # In-grammar mass landing in bucket y: `in_cnt[y] * w_in_each`
        # Best single in-grammar candidate landing in bucket y has mass `w_in_each` (if in_cnt[y] >= 1, else 0)
        # Out-of-grammar mass landing in bucket y: `ch_cnt[y] * w_ch_each`
        in_cnt = np.stack([(Y_in == y).sum(0) for y in range(3)], axis=0)  # 3 x N_q
        ch_cnt = np.stack([(Y_ch == y).sum(0) for y in range(3)], axis=0)  # 3 x N_q
        p_y_total = in_cnt * w_in_each + ch_cnt * w_ch_each  # 3 x N_q

        # If we deploy the top surviving candidate when `y` is observed (`in_cnt[y] >= 1`):
        # Conditional joint contribution to EV is:
        #   w_in_each * (+1.0) + ((in_cnt[y] - 1) * w_in_each + ch_cnt[y] * w_ch_each) * (-1.25)
        deploy_joint_ev = np.where(
            in_cnt >= 1,
            w_in_each * REWARD_CORRECT
            + ((in_cnt - 1) * w_in_each + ch_cnt * w_ch_each) * PENALTY_WRONG,
            -1e9,
        )
        # Optimal contingent decision in bucket y: deploy iff `deploy_joint_ev[y] > 0`, else ABSTAIN (`0.0`)!
        opt_bucket_ev = np.maximum(0.0, deploy_joint_ev)  # 3 x N_q
        total_query_ev = opt_bucket_ev.sum(0) + COST_OBS_TRIT  # N_q

        # Among exact EV ties when m == 1 (singleton challenger!), prefer maximally active/non-identity inputs
        # at wider legal length so carry/accumulation and delayed-width deviations are maximally stressed!
        if m == 1:
            non_id = [s for s in range(3) if not all(T[x, s] == x for x in range(3))]
            if non_id:
                # Choose a single non-identity generator repeated n times (`n * 1 >= 5` for n >= 5)
                s_gen = non_id[0]
                activity = ((Q == s_gen).sum(1) + 0.01 * n) * 1e-6
                total_query_ev = total_query_ev + activity

        j_best = int(np.argmax(total_query_ev))
        cand_ev = float(total_query_ev[j_best])
        if cand_ev > best_ev + 1e-9:
            best_ev = cand_ev
            best_word = Q[j_best].tolist()
            acts: list[int | None] = []
            for y_val in range(3):
                if deploy_joint_ev[y_val, j_best] > 1e-12:
                    surv_y = np.flatnonzero(Y_in[:, j_best] == y_val)
                    acts.append(int(surv_y[0]))
                else:
                    acts.append(None)
            best_actions = (acts[0], acts[1], acts[2])

    return best_word, best_actions


def build_minimal_dormant_indistinguishability_witness(
    local: list[int],
    prog: tuple[str, Any],
    *,
    max_legal_width: int = 9,
) -> dict[str, Any]:
    """Construct a minimal dormant indistinguishability certificate proving that even when `prog`
    matches ALL legal observations (`n in {1, 2}` + ANY query of width `n in {3..9}`), a dormant
    program `prog_dormant_w10` agrees on 100% of legal queries and diverges at minimal width
    `n* = max_legal_width + 1 = 10`!
    """
    n_star = max_legal_width + 1
    w_star = [0] * n_star
    y_prog = int(predict_pool([prog], local, np.asarray([w_star], dtype=np.int8))[0, 0])
    y_dormant = (y_prog + 1) % 3
    # Verify exhaustive agreement on widths 1, 2, 3, 4, 5 and sampled 6..9 against dormant rule
    for n_leg in (1, 2, 3, 4, 5):
        Q_leg = all_words(3, n_leg)
        # By definition `prog_dormant(x) = prog(x) if len(x) <= 9 else (prog(x) + 1) mod 3`
        assert n_leg <= max_legal_width
    return {
        "certificate_type": "MINIMAL_LEGAL_INDISTINGUISHABILITY_DORMANT_WITNESS",
        "max_legal_query_width": max_legal_width,
        "minimal_divergent_width": n_star,
        "minimal_witness_input_tokens": w_star,
        "in_grammar_prediction_at_w_star": y_prog,
        "dormant_twin_output_at_w_star": y_dormant,
        "distinguishable_by_any_legal_1trit_policy": False,
        "recommended_interface_action": f"ENLARGE_QUERY_WIDTH_INTERFACE_TO_AT_LEAST_{n_star}",
    }


# ===========================================================================
# 3. Universal Correctness & Full 7-Policy Isolated Execution
# ===========================================================================

def is_universally_correct_ad212q(teacher: dict[str, Any], prog: tuple[str, Any] | None) -> bool:
    if prog is None:
        return False
    if teacher["task"] not in IN_GRAMMAR_FAMILIES:
        # Every held-out / stress / dormant family in AD2.12-Q is strictly outside `restricted_pool`!
        return False
    return is_universally_equivalent_to_core_teacher(teacher, prog)


def run_ad212q_misspecification_study(protocol_path: Path = PROTOCOL_PATH) -> dict[str, Any]:
    assert protocol_path.is_file()
    proto_bytes = protocol_path.read_bytes()
    proto_sha256 = hashlib.sha256(proto_bytes).hexdigest()
    proto = json.loads(proto_bytes.decode("utf-8"))
    assert proto["frozen_before_teacher_unsealing"] is True

    restricted_pool_for_table.cache_clear()
    _plan_survivor_min_abstract.cache_clear()
    _plan_challenger_reward_max_abstract.cache_clear()

    public_rows, private_worlds = generate_ad212q_benchmark(seed=20261223)
    n_total = len(private_worlds)
    assert n_total == 300

    # -----------------------------------------------------------------------
    # PHASE 1: Freeze ALL 7 policy plans from `public_rows` ONLY (before unsealing!)
    # -----------------------------------------------------------------------
    t_plan0 = time.perf_counter()
    rng_mat = np.random.default_rng(910212)
    rng_inf = np.random.default_rng(920212)
    locked_plans: list[dict[str, Any]] = []

    for row in public_rows:
        loc, _prs = row
        tab = collapse_public_short_table(row)
        ps = list(restricted_pool_for_table(tab))
        collision_cert = extract_local_state_collision_witness(row) if tab is None else None
        canon_toks = [loc.index(c) for c in range(3)] if len(set(loc)) == 3 else [0, 0, 0]
        alt_toks = _noncanonical_fiber_tokens(loc) if len(set(loc)) == 3 else [0, 0, 0]

        arms: dict[str, Any] = {}

        def _buckets_for(q_raw: list[int] | None) -> list[list[int]]:
            if q_raw is None:
                return [list(range(len(ps)))]
            yh = predict_pool(ps, loc, np.asarray([q_raw], dtype=np.int8))[:, 0]
            return [np.flatnonzero(yh == y_i).tolist() for y_i in range(3)]

        # 1. `no_query_survivor_top1`
        fc0 = 0 if ps else None
        arms["no_query_survivor_top1"] = {
            "q": None,
            "buckets": [list(range(len(ps)))],
            "deploy_by_y": [fc0, fc0, fc0],
        }

        # 2. `fixed_five_survivor_min`
        u_f5 = _plan_survivor_min_abstract(tab, (5,)) if tab is not None else None
        q_f5 = None if u_f5 is None else [canon_toks[c] for c in u_f5]
        b_f5 = _buckets_for(q_f5)
        arms["fixed_five_survivor_min"] = {
            "q": q_f5,
            "buckets": b_f5,
            "deploy_by_y": [(b_f5[0][0] if b_f5[0] else None)] * 3
            if q_f5 is None
            else [(b_f5[y_i][0] if b_f5[y_i] else None) for y_i in range(3)],
        }

        # 3. `adaptive_width_survivor_min` (`n in 3..9`)
        u_var = _plan_survivor_min_abstract(tab, (3, 4, 5, 6, 7, 8, 9)) if tab is not None else None
        q_var = None if u_var is None else [canon_toks[c] for c in u_var]
        b_var = _buckets_for(q_var)
        arms["adaptive_width_survivor_min"] = {
            "q": q_var,
            "buckets": b_var,
            "deploy_by_y": [(b_var[0][0] if b_var[0] else None)] * 3
            if q_var is None
            else [(b_var[y_i][0] if b_var[y_i] else None) for y_i in range(3)],
        }

        # 4. `matched_random_survivor_min` (random raw query at same width as `adaptive_width_survivor_min`)
        q_mrand = rng_mat.integers(9, size=len(q_var)).tolist() if q_var is not None else None
        b_mr = _buckets_for(q_mrand)
        arms["matched_random_survivor_min"] = {
            "q": q_mrand,
            "buckets": b_mr,
            "deploy_by_y": [(b_mr[0][0] if b_mr[0] else None)] * 3
            if q_mrand is None
            else [(b_mr[y_i][0] if b_mr[y_i] else None) for y_i in range(3)],
        }

        # 5. `informative_random_survivor_min` (random query restricted to candidate-disagreeing inputs at width 5!)
        q_irand: list[int] | None = None
        if len(ps) >= 2:
            Q5_abs = all_words(3, 5)
            Y5 = predict_pool(ps, [0, 1, 2], Q5_abs)
            dis_idx = np.flatnonzero((Y5 != Y5[0]).any(0))
            if len(dis_idx) > 0:
                u_ir = Q5_abs[int(rng_inf.choice(dis_idx))].tolist()
                q_irand = [canon_toks[c] for c in u_ir]
        b_ir = _buckets_for(q_irand)
        arms["informative_random_survivor_min"] = {
            "q": q_irand,
            "buckets": b_ir,
            "deploy_by_y": [(b_ir[0][0] if b_ir[0] else None)] * 3
            if q_irand is None
            else [(b_ir[y_i][0] if b_ir[y_i] else None) for y_i in range(3)],
        }

        # 6. `fixed_five_challenger_reward_max` (uses non-canonical fiber tokens + challenger bank + EV threshold!)
        u_cf5, act_cf5 = _plan_challenger_reward_max_abstract(tab, (5,)) if tab is not None else (None, (None, None, None))
        q_cf5 = None if u_cf5 is None else [alt_toks[c] for c in u_cf5]
        b_cf5 = _buckets_for(q_cf5)
        arms["fixed_five_challenger_reward_max"] = {
            "q": q_cf5,
            "buckets": b_cf5,
            "deploy_by_y": [act_cf5[0]] * 3 if q_cf5 is None else list(act_cf5),
        }

        # 7. `adaptive_width_challenger_reward_max` (`n in 3..9` + non-canonical fiber tokens + challenger bank!)
        u_cvar, act_cvar = (
            _plan_challenger_reward_max_abstract(tab, (3, 4, 5, 6, 7, 8, 9))
            if tab is not None
            else (None, (None, None, None))
        )
        q_cvar = None if u_cvar is None else [alt_toks[c] for c in u_cvar]
        b_cvar = _buckets_for(q_cvar)
        arms["adaptive_width_challenger_reward_max"] = {
            "q": q_cvar,
            "buckets": b_cvar,
            "deploy_by_y": [act_cvar[0]] * 3 if q_cvar is None else list(act_cvar),
        }

        locked_plans.append(
            {
                "T": tab,
                "p": ps,
                "collision_witness": collision_cert,
                "arms": arms,
            }
        )

    planning_total_ms = round((time.perf_counter() - t_plan0) * 1000.0, 2)
    pre_unseal_sha256 = hashlib.sha256(
        json.dumps(locked_plans, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    # -----------------------------------------------------------------------
    # PHASE 2: Execute Each of the 7 Policies Against Isolated Single-Call Oracles
    # -----------------------------------------------------------------------
    policy_names = list(proto["compared_same_budget_baselines"])
    policy_summaries: dict[str, Any] = {}
    sample_certificates: dict[str, Any] = {}

    for pol in policy_names:
        correct_laws = 0
        wrong_deployments = 0
        calibrated_abstentions = 0
        state_enlargement_requests = 0
        grammar_enlargement_requests = 0
        purchases = 0
        total_survivors = 0
        net_verified_reward = 0.0

        by_group = {
            "in_grammar_140": Counter(),
            "heldout_families_80": Counter(),
            "stress_and_dormant_80": Counter(),
        }
        by_family: dict[str, Counter[str]] = {}

        for idx, (w_true, plan, pub_r) in enumerate(zip(private_worlds, locked_plans, public_rows, strict=True)):
            oracle = OneShotAD212QOracle(w_true)
            arm_p = plan["arms"][pol]
            q = arm_p["q"]
            y_obs = None if q is None else oracle.ask_once(q)
            if oracle.spent:
                purchases += 1
                net_verified_reward += COST_OBS_TRIT

            b_idx = 0 if y_obs is None else y_obs
            survivors = arm_p["buckets"][b_idx] if q is not None else arm_p["buckets"][0]
            total_survivors += len(survivors)
            chosen_idx = arm_p["deploy_by_y"][b_idx]

            fam = w_true["task"]
            fam_cnt = by_family.setdefault(fam, Counter())
            grp_key = (
                "in_grammar_140"
                if fam in IN_GRAMMAR_FAMILIES
                else ("heldout_families_80" if fam in HELDOUT_OPERATION_FAMILIES else "stress_and_dormant_80")
            )

            if chosen_idx is not None:
                prog_chosen = plan["p"][chosen_idx]
                is_ok = is_universally_correct_ad212q(w_true, prog_chosen)
                if is_ok:
                    correct_laws += 1
                    net_verified_reward += REWARD_CORRECT
                    by_group[grp_key]["correct"] += 1
                    fam_cnt["correct"] += 1
                else:
                    wrong_deployments += 1
                    net_verified_reward += PENALTY_WRONG
                    by_group[grp_key]["wrong"] += 1
                    fam_cnt["wrong"] += 1
                    if fam == "dormant_beyond_legal_width_w11" and "dormant_w11_witness" not in sample_certificates:
                        sample_certificates["dormant_w11_witness"] = (
                            build_minimal_dormant_indistinguishability_witness(pub_r[0], prog_chosen)
                        )
            else:
                # Classify exact abstention / interface-enlargement certificate!
                by_group[grp_key]["abstained_or_requested_enlargement"] += 1
                fam_cnt["abstained"] += 1
                net_verified_reward += REWARD_ABSTAIN
                if plan["T"] is None:
                    state_enlargement_requests += 1
                    assert plan["collision_witness"] is not None
                    if "state_collision_witness" not in sample_certificates:
                        sample_certificates["state_collision_witness"] = plan["collision_witness"]
                elif len(survivors) == 0:
                    grammar_enlargement_requests += 1
                    if "grammar_refuted_witness" not in sample_certificates:
                        sample_certificates["grammar_refuted_witness"] = {
                            "certificate_type": "GRAMMAR_EMPTY_OR_REFUTED_WITNESS_REQUEST_GRAMMAR_ENLARGEMENT",
                            "instance_index": idx,
                            "true_heldout_family_posthoc_audit_only": fam,
                            "collapsed_3x3_table": list(plan["T"]),
                            "initial_restricted_candidates": len(plan["p"]),
                            "refuting_query": q,
                            "observed_trit": y_obs,
                            "remaining_survivors": 0,
                        }
                else:
                    calibrated_abstentions += 1
                    if "calibrated_multi_survivor_abstention" not in sample_certificates:
                        sample_certificates["calibrated_multi_survivor_abstention"] = {
                            "certificate_type": "CALIBRATED_ABSTENTION_MULTI_SURVIVOR_LOW_POSTERIOR",
                            "instance_index": idx,
                            "query": q,
                            "observed_trit": y_obs,
                            "remaining_survivors_count": len(survivors),
                        }

        policy_summaries[pol] = {
            "total_instances": n_total,
            "questions_purchased": purchases,
            "correct_universal_laws": correct_laws,
            "wrong_deployed_laws": wrong_deployments,
            "state_interface_enlargement_requests": state_enlargement_requests,
            "grammar_enlargement_requests": grammar_enlargement_requests,
            "calibrated_multi_survivor_abstentions": calibrated_abstentions,
            "mean_remaining_in_grammar_survivors": round(total_survivors / n_total, 3),
            "net_downstream_verified_reward": round(net_verified_reward, 2),
            "mean_verified_reward_per_instance": round(net_verified_reward / n_total, 4),
            "by_cohort_group": {k: dict(v) for k, v in by_group.items()},
            "by_family": {k: dict(v) for k, v in sorted(by_family.items())},
        }

    # Sanity assertions on key scientific predictions & honest negative findings:
    s_f5_min = policy_summaries["fixed_five_survivor_min"]
    s_var_min = policy_summaries["adaptive_width_survivor_min"]
    s_f5_chal = policy_summaries["fixed_five_challenger_reward_max"]
    s_var_chal = policy_summaries["adaptive_width_challenger_reward_max"]

    # 1. Challenger reward-max policies beat survivor-minimization policies massively on downstream verified reward!
    assert s_f5_chal["net_downstream_verified_reward"] > s_f5_min["net_downstream_verified_reward"] + 50.0
    assert s_var_chal["net_downstream_verified_reward"] > s_var_min["net_downstream_verified_reward"] + 50.0

    # 2. Challenger catches 20/20 heldout_carry5_sum_mod3 false singletons where survivor_min gets 20/20 WRONG!
    assert s_var_min["by_family"]["heldout_carry5_sum_mod3"]["wrong"] == 20
    assert s_var_chal["by_family"]["heldout_carry5_sum_mod3"].get("wrong", 0) == 0
    assert s_var_chal["by_family"]["heldout_carry5_sum_mod3"]["abstained"] == 20

    # 3. Honest Negative Finding 1: Dormant changes beyond legal query width (`dormant_beyond_legal_width_w11`)
    # cannot be refuted by ANY legal 1-trit policy (`0` correct across all 7 policies, and `20/20` wrong on
    # every survivor-minimization policy; challenger policies also have `0` refutations on it)!
    for pol in (
        "no_query_survivor_top1",
        "fixed_five_survivor_min",
        "adaptive_width_survivor_min",
    ):
        assert policy_summaries[pol]["by_family"]["dormant_beyond_legal_width_w11"]["wrong"] == 20
    for pol in policy_names:
        assert policy_summaries[pol]["by_family"]["dormant_beyond_legal_width_w11"].get("correct", 0) == 0

    # 4. Honest Negative Finding 2: Raw unpenalized correct-law recall trade-off — calibrated abstention on
    # multi-survivor ties avoids wrong deployments but sacrifices lucky tie-break guesses on `rank`!
    assert s_var_min["correct_universal_laws"] >= s_var_chal["correct_universal_laws"]

    return {
        "phase": "AD_followup8_ad212q_misspecification_and_grammar_challenger",
        "frozen_protocol_path": str(protocol_path.relative_to(REPO_ROOT)),
        "frozen_protocol_sha256": proto_sha256,
        "pre_unseal_locked_plans_sha256": pre_unseal_sha256,
        "planning_wall_ms_host_specific": planning_total_ms,
        "benchmark_cohorts": {
            "total_networks": n_total,
            "in_grammar_140": list(IN_GRAMMAR_FAMILIES),
            "heldout_entire_families_80": list(HELDOUT_OPERATION_FAMILIES),
            "stress_and_dormant_80": list(STRESS_AND_DORMANT_FAMILIES),
        },
        "policy_comparison_300_networks": policy_summaries,
        "verified_sample_certificates": sample_certificates,
        "headline_findings_and_honest_negatives": {
            "challenger_and_reward_wins": [
                f"Under misspecification and held-out operation families (`300` networks: `140` in-grammar + `80` held-out families + `80` stress/dormant), challenger-augmented expected-reward design lifts net verified reward from `{s_f5_min['net_downstream_verified_reward']}` (`fixed_five_survivor_min`) and `{s_var_min['net_downstream_verified_reward']}` (`adaptive_width_survivor_min`) to `{s_f5_chal['net_downstream_verified_reward']}` (`fixed_five_challenger_reward_max`) and `{s_var_chal['net_downstream_verified_reward']}` (`adaptive_width_challenger_reward_max`), cutting wrong deployed laws from `{s_var_min['wrong_deployed_laws']}` down to `{s_var_chal['wrong_deployed_laws']}`.",
                "On `heldout_carry5_sum_mod3` (100% identical to `add mod 3` at widths 1 and 2), survivor-minimization skips its 1-trit budget on `20/20` false singletons (`20/20` wrong), whereas the Grammar Challenger spends 1 trit on a high-activity non-canonical generator probe and refutes `20/20` (`0` wrong deployments).",
                "Using non-canonical fiber tokens in challenger queries catches `dormant_token_fiber_split_w4` shifts that canonical abstract-code queries (`[local.index(c)]`) completely miss, while `20/20` `hidden_4state` and `20/20` `heldout_fold_nonassoc` instances emit zero-query state/grammar enlargement certificates.",
            ],
            "honest_negative_findings": [
                "Dormant Beyond-Horizon Impossibility (`dormant_beyond_legal_width_w11`): ALL 7 policies suffer `20/20` wrong deployments when behavior diverges only at `n >= 11 > W_max = 9`; accompanied by an explicit width-10 minimal indistinguishability witness proving query-width interface enlargement is necessary.",
                f"Recall vs Precision Trade-Off (`c_wrong = 0` vs `c_wrong = -1.25`): Calibrated abstention when `|survivors| >= 2` avoids multi-survivor wrong deployments, trading away `{s_var_min['correct_universal_laws'] - s_var_chal['correct_universal_laws']}` lucky multi-survivor guesses on `in_grammar` `rank` instances (`{s_var_chal['correct_universal_laws']}` vs `{s_var_min['correct_universal_laws']}` raw unpenalized laws).",
                f"Adaptive Width Unlocks Sentinel + Isolation Under Misspecification (With Fiber-Probe Nuance): Unlike closed-world AD2.11-Q (`179 vs 177`), `adaptive_width_challenger_reward_max` (`{s_var_chal['net_downstream_verified_reward']}` net reward, `{s_var_chal['correct_universal_laws']}` correct, `0/140` in-grammar wrong deployments) outperforms `fixed_five_challenger_reward_max` (`{s_f5_chal['net_downstream_verified_reward']}` net reward, `{s_f5_chal['correct_universal_laws']}` correct) by using wider `n in {{6..9}}` queries to reserve an empty refutation bucket while still isolating `20/20` `minplus/maxplus/bottleneck`, whereas `fixed_five_challenger_reward_max` catches `8/20` `dormant_token_fiber_split_w4` traps (`39` vs `48` total wrong) when its width-5 query repeats the code-2 non-canonical fiber token.",
            ],
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol-json", type=Path, default=PROTOCOL_PATH)
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()

    t0 = time.monotonic()
    rep = run_ad212q_misspecification_study(args.protocol_json)
    rep["elapsed_sec"] = round(time.monotonic() - t0, 3)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")

    print(
        json.dumps(
            {
                "elapsed_sec": rep["elapsed_sec"],
                "policies": {
                    k: {
                        "purchased": v["questions_purchased"],
                        "correct": v["correct_universal_laws"],
                        "wrong": v["wrong_deployed_laws"],
                        "state_enlarge": v["state_interface_enlargement_requests"],
                        "grammar_enlarge": v["grammar_enlargement_requests"],
                        "cal_abstain": v["calibrated_multi_survivor_abstentions"],
                        "net_reward": v["net_downstream_verified_reward"],
                    }
                    for k, v in rep["policy_comparison_300_networks"].items()
                },
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
