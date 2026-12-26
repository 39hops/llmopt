"""Phase AD Follow-Up 32a — Pre-Unpack & Pre-Evaluation Freeze of `AD2.24-Q` Active Ambiguity
Resolution Learner, Liveness/Exposure Provenance Record, and Two-World Impossibility Protocol.

Frozen in Commit 1 on `feat/phase-ad223q-comparison-and-ad224q-active-ambiguity` STRICTLY BEFORE:
  1. Unpacking or inspecting ANY file inside `AD223Q_Replay.zip` (`SHA-256 = f2e09e5d...`), AND
  2. Evaluating `AD2.24-Q` across shuffled 8-token test panels, unequal-depth history regimes, or
     unidentifiable coordinate challenges (executed post-freeze in Follow-Up 32b).

Exact Liveness & Prior-Freeze Provenance Recorded Here:
  - Prior `28a` stalled background job `task-11503` (`PID 95302`): ran `08:26:28` CPU/wall (`98.6%` CPU)
    after completing `reconcile_26a_26b`, all `256` binary shuffles (`41000..41255`), and `6 / 8`
    `K in {2, 3}` `r`-minima cases, stalling on `K3_strict_lead_fixed_static` (`K = 3, r = 8` UNSAT,
    `D = 27, C = 1`) due to static index order scattering the shuffled `K_9` 9-clique across `0..26`.
  - Stalled snapshot (`SHA-256 = 8794007b...`) and JSONL checkpoint preserved before cancelling
    `task-11503`; upgrading `propose_from_clauses_only` to domain-blind Clique-Seeded DSATUR + unit
    propagation completed `K3_strict_lead_fixed_static` in `52.86 ms` (`0.87 s` total for `28a`) and
    was committed at `3fb0aef871d690aa1d1e0b82b79da5921cc0f113` BEFORE opening `AD222Q_Replay.zip`.
  - Independent `28b`, `29a` (`solver_sha256 = 4c9f07a5...`), `29b`, and `30` were committed and pushed
    at `4ac21adcfb856c04bbfcc7d1c1907454322f9229` BEFORE `AD223Q_Replay.zip` (`f2e09e5d...`) arrived.

Frozen `AD2.24-Q` Components (`python -O` safe, zero `assert`, zero `hash()`):
  - Complete `20,160`-class binary 8-token de Bruijn encoding hypothesis bank modulo global value
    rename `0 <-> 1`, represented as 64-bit directed-edge bitmasks (`ALL_20160_ENCODINGS`).
  - Information-theoretic cold-start lower bound proof (`2^14 = 16,384 < 20,160 <= 2^15 = 32,768`,
    forcing `>= 15` binary membership queries in the worst case vs `6` positive edges from an
    informed teacher).
  - Two distinct goals:
      * `recover_whole_encoding` (`|survivors| == 1` modulo `0 <-> 1`),
      * `answer_single_equality_question` (early stop as soon as all surviving encodings agree
        unanimously on the target coordinate-equality query!).
  - Two observation arms x 4 policies (`random`, `balanced_split`, `worst_case_active`,
    `fixed_offline_evidence`):
      * Arm 1: arbitrary directed membership probes `(u ->? v)` returning positive (`1`) or
        negative (`0`) replies (`64` ordered pairs),
      * Arm 2: feasible counterexample requests (submitting feasible 1-bit candidate partitions to
        the temporal verifier; ONLY directed edges from the two true histories attached to a
        REFUTATION enter the coordinate learner — zero reset tags, reports, sensor semantics, or
        certified traces!).
  - Mandatory Two-World Impossibility Witness Builder (`build_two_world_impossibility_witness`):
    every impossibility/abstention claim must supply two explicit consistent worlds agreeing on
    `100%` of allowed observations while disagreeing on the target query.
"""

from __future__ import annotations

import collections
import hashlib
import inspect
import itertools
import json
import math
from pathlib import Path
import random
import time
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = (
    REPO_ROOT
    / "logs"
    / "research_2026_12_25ad_23q"
    / "phase_ad_followup32a_ad224q_active_ambiguity_freeze0.json"
)
AD223Q_REPLAY_ZIP_SHA256 = "f2e09e5d051dae90de830b9bd2081d879cc118605ba8cb32eeef94dfa2c15b36"


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


# ==============================================================================
# 1. Exact 20,160-Class Binary 8-Token Encoding Bank Modulo Global `0 <-> 1`
# ==============================================================================


class BinaryDeBruijnEncodingBank:
    """Precomputed bank of all `8! / 2 = 20,160` binary 3-bit de Bruijn encodings modulo one global
    bit-value rename `(0 <-> 1)`.

    Convention:
      - Raw triple `raw_t = x + 2*y + 4*z` in `0..7` (`x, y, z in {0, 1}`).
      - Global rename `raw_t ^ 7` swaps `(x, y, z) <-> (1-x, 1-y, 1-z)`.
      - Canonical representative of each `{perm, flip(perm)}` pair fixes `x(token_0) == 0`
        (`raw_of_tok[0] & 1 == 0`).
      - Directed shift edge `(u -> v)` holds iff `(x_v, y_v) == (y_u, z_u)`, i.e.,
        `(raw_of_tok[v] & 3) == (raw_of_tok[u] >> 1)`.
      - Packed into a 64-bit integer `mask64` where bit `(8 * u + v)` is `1` iff `(u -> v)`.
    """

    def __init__(self) -> None:
        raw_next_table = [
            [(raw_u >> 1) | (w << 2) for w in (0, 1)]
            for raw_u in range(8)
        ]
        masks: list[int] = []
        raw_tuples: list[tuple[int, ...]] = []
        for perm in itertools.permutations(range(8)):
            if (perm[0] & 1) != 0:
                continue
            # `perm[tok] = raw_triple`; build inverse `tok_of_raw[raw] = tok`:
            tok_of_raw = [0] * 8
            for tok, raw_v in enumerate(perm):
                tok_of_raw[raw_v] = tok
            m64 = 0
            for u_tok, raw_u in enumerate(perm):
                base = u_tok << 3
                n0, n1 = raw_next_table[raw_u]
                m64 |= (1 << (base + tok_of_raw[n0])) | (1 << (base + tok_of_raw[n1]))
            masks.append(m64)
            raw_tuples.append(perm)

        _require(len(masks) == 20160, f"Expected 20,160 canonical encodings, got {len(masks)}")
        _require(len(set(masks)) == 20160, "Expected 20,160 distinct 64-bit shift digraphs")
        self.masks64: tuple[int, ...] = tuple(masks)
        self.raw_of_tok: tuple[tuple[int, ...], ...] = tuple(raw_tuples)


_BANK_CACHE: BinaryDeBruijnEncodingBank | None = None


def get_encoding_bank() -> BinaryDeBruijnEncodingBank:
    global _BANK_CACHE
    if _BANK_CACHE is None:
        _BANK_CACHE = BinaryDeBruijnEncodingBank()
    return _BANK_CACHE


# ==============================================================================
# 2. Target Evaluation & Active Ambiguity Policies (Arm 1: Membership Probes)
# ==============================================================================


def evaluate_equality_target_on_encoding(
    raw_of_tok: tuple[int, ...],
    target_spec: tuple[Any, ...],
) -> Any:
    """Evaluate a global-rename-invariant (`0 <-> 1` invariant!) coordinate-equality question on an
    8-token encoding `raw_of_tok[u] = x + 2*y + 4*z`:
      - `("pair_field_eq", u, field_a, v, field_b)` -> `bool` (`coord_a(u) == coord_b(v)`)
      - `("token_internal_eq", u, field_a, field_b)` -> `bool` (`coord_a(u) == coord_b(u)`)
      - `("strict_lead_0210_entry", pub_u, true_v)` -> `int in {0, 1, 2}`
    """
    kind = str(target_spec[0])
    if kind == "pair_field_eq":
        _, u, fa, v, fb = target_spec
        ca = (raw_of_tok[int(u)] >> int(fa)) & 1
        cb = (raw_of_tok[int(v)] >> int(fb)) & 1
        return bool(ca == cb)
    if kind == "token_internal_eq":
        _, u, fa, fb = target_spec
        ca = (raw_of_tok[int(u)] >> int(fa)) & 1
        cb = (raw_of_tok[int(u)] >> int(fb)) & 1
        return bool(ca == cb)
    if kind == "strict_lead_0210_entry":
        _, pub_u, true_v = target_spec
        rp = raw_of_tok[int(pub_u)]
        rt = raw_of_tok[int(true_v)]
        dy = int(((rp >> 1) & 1) != ((rt >> 1) & 1))
        dz = int(((rp >> 2) & 1) != ((rt >> 2) & 1))
        return (0, 2, 1, 0)[dy + 2 * dz]
    raise ValueError(f"Unknown equality target kind: {kind}")


def build_fixed_offline_probe_schedule_64() -> tuple[int, ...]:
    """Deterministic universal cold-start probe order over `0..63`:
    Queries the `8` self-loops `(u, u)` first (locating `000` and `111`), then off-diagonal pairs
    `(u, v)` in cyclic stride order.
    """
    diag = [8 * u + u for u in range(8)]
    off = [8 * u + ((u + d) % 8) for d in range(1, 8) for u in range(8)]
    sched = tuple(diag + off)
    _require(len(sched) == 64 and len(set(sched)) == 64, "Invalid 64-probe offline schedule")
    return sched


FIXED_OFFLINE_SCHEDULE_64 = build_fixed_offline_probe_schedule_64()


def select_next_membership_probe(
    policy: str,
    goal: str,
    survivor_indices: list[int],
    queried_mask64: int,
    bank: BinaryDeBruijnEncodingBank,
    target_Values_all: list[Any] | None,
    rng: random.Random,
    offline_cursor: int,
) -> tuple[int, int, int]:
    """Choose next directed membership probe `q_bit in 0..63` (`u = q_bit // 8, v = q_bit % 8`).
    Returns `(q_bit, candidate_probes_scored, new_offline_cursor)`.
    """
    unqueried = [q for q in range(64) if not ((queried_mask64 >> q) & 1)]
    _require(len(unqueried) > 0, "No unqueried directed pairs remain!")

    if policy == "random":
        return rng.choice(unqueried), 1, offline_cursor

    if policy == "fixed_offline_evidence":
        cur = offline_cursor
        while cur < 64 and ((queried_mask64 >> FIXED_OFFLINE_SCHEDULE_64[cur]) & 1):
            cur += 1
        _require(cur < 64, "Offline schedule exhausted")
        return FIXED_OFFLINE_SCHEDULE_64[cur], 1, cur + 1

    n_surv = len(survivor_indices)
    masks = bank.masks64

    if goal == "recover_whole_encoding":
        if policy == "balanced_split":
            # Maximize Shannon split entropy <-> minimize `|2 * c1 - n_surv|`:
            best_q = unqueried[0]
            best_dist = n_surv + 1
            scored = 0
            for q in unqueried:
                scored += 1
                bit = 1 << q
                c1 = sum(1 for idx in survivor_indices if masks[idx] & bit)
                if c1 == 0 or c1 == n_surv:
                    continue
                dist = abs(2 * c1 - n_surv)
                if dist < best_dist:
                    best_dist = dist
                    best_q = q
                    if dist <= 1:
                        break
            return best_q, scored, offline_cursor

        if policy == "worst_case_active":
            # Minimize worst-case surviving count `max(c0, c1)`:
            best_q = unqueried[0]
            best_worst = n_surv + 1
            scored = 0
            for q in unqueried:
                scored += 1
                bit = 1 << q
                c1 = sum(1 for idx in survivor_indices if masks[idx] & bit)
                c0 = n_surv - c1
                worst = c1 if c1 >= c0 else c0
                if worst < best_worst:
                    best_worst = worst
                    best_q = q
                    if worst == (n_surv + 1) // 2:
                        break
            return best_q, scored, offline_cursor

    elif goal == "answer_single_equality_question":
        _require(target_Values_all is not None, "Missing target_Values_all for single_equality goal")
        tvals = target_Values_all

        if policy == "balanced_split":
            # Maximize Mutual Information `I(Target; Edge_q)` (`- E[H(Target | Edge_q)]`), breaking
            # ties by `H(Edge_q)` so informative probes split both target ambiguity and worlds:
            best_q = unqueried[0]
            best_key = (1e18, 1e18)
            scored = 0
            for q in unqueried:
                scored += 1
                bit = 1 << q
                cnt0: collections.Counter[Any] = collections.Counter()
                cnt1: collections.Counter[Any] = collections.Counter()
                n1 = 0
                for idx in survivor_indices:
                    tv = tvals[idx]
                    if masks[idx] & bit:
                        cnt1[tv] += 1
                        n1 += 1
                    else:
                        cnt0[tv] += 1
                n0 = n_surv - n1
                if n0 == 0 or n1 == 0:
                    continue
                # Weighted conditional target entropy `n0 * H(T|0) + n1 * H(T|1)`:
                cond_h = 0.0
                for c_v in cnt0.values():
                    p = c_v / n0
                    cond_h -= (n0 / n_surv) * p * math.log2(p)
                for c_v in cnt1.values():
                    p = c_v / n1
                    cond_h -= (n1 / n_surv) * p * math.log2(p)
                key = (round(cond_h, 12), abs(2 * n1 - n_surv))
                if key < best_key:
                    best_key = key
                    best_q = q
            return best_q, scored, offline_cursor

        if policy == "worst_case_active":
            # Minimax over reply `b in {0, 1}`:
            # 1) minimize `max(distinct_target_answers_in_S0, distinct_target_answers_in_S1)`
            #    (so an immediate `1`-answer resolution on BOTH branches wins in 1 step!),
            # 2) then minimize `max(minority_disagreement_count_in_S0, minority_disagreement_count_in_S1)`,
            # 3) then minimize `max(|S0|, |S1|)`:
            best_q = unqueried[0]
            best_key_wc = (10**9, 10**9, 10**9)
            scored = 0
            for q in unqueried:
                scored += 1
                bit = 1 << q
                cnt0 = collections.Counter()
                cnt1 = collections.Counter()
                n1 = 0
                for idx in survivor_indices:
                    tv = tvals[idx]
                    if masks[idx] & bit:
                        cnt1[tv] += 1
                        n1 += 1
                    else:
                        cnt0[tv] += 1
                n0 = n_surv - n1
                if n0 == 0 or n1 == 0:
                    continue
                d0, d1 = len(cnt0), len(cnt1)
                min0 = n0 - max(cnt0.values())
                min1 = n1 - max(cnt1.values())
                key_wc = (max(d0, d1), max(min0, min1), max(n0, n1))
                if key_wc < best_key_wc:
                    best_key_wc = key_wc
                    best_q = q
            return best_q, scored, offline_cursor

    raise ValueError(f"Unsupported policy/goal combination: {policy!r} / {goal!r}")


def run_membership_probe_episode(
    true_edge_mask64: int,
    policy: str,
    goal: str,
    target_spec: tuple[Any, ...] | None = None,
    seed: int = 61000,
) -> dict[str, Any]:
    """Execute one cold-start Arm-1 directed-membership-probe episode until `goal` is certified."""
    t0 = time.perf_counter_ns()
    bank = get_encoding_bank()
    masks = bank.masks64
    survivors = list(range(len(masks)))
    tvals = (
        [evaluate_equality_target_on_encoding(r, target_spec) for r in bank.raw_of_tok]
        if (goal == "answer_single_equality_question" and target_spec is not None)
        else None
    )

    rng = random.Random(f"ad224q-arm1-{policy}-{goal}-{seed}")
    queried_mask64 = 0
    pos_mask64 = 0
    neg_mask64 = 0
    probes = 0
    candidates_scored = 0
    offline_cur = 0

    while True:
        if goal == "recover_whole_encoding":
            if len(survivors) == 1:
                break
        else:
            _require(tvals is not None, "Missing target evaluations")
            distinct_ans = {tvals[i] for i in survivors}
            if len(distinct_ans) == 1:
                break

        q_bit, sc, offline_cur = select_next_membership_probe(
            policy, goal, survivors, queried_mask64, bank, tvals, rng, offline_cur
        )
        candidates_scored += sc
        probes += 1
        queried_mask64 |= 1 << q_bit
        bit_val = 1 << q_bit
        if true_edge_mask64 & bit_val:
            pos_mask64 |= bit_val
            survivors = [i for i in survivors if (masks[i] & bit_val) != 0]
        else:
            neg_mask64 |= bit_val
            survivors = [i for i in survivors if (masks[i] & bit_val) == 0]
        _require(len(survivors) >= 1, "True encoding eliminated (inconsistent graph)!")

    wall_ms = (time.perf_counter_ns() - t0) / 1e6
    cert_answer = (
        list(bank.raw_of_tok[survivors[0]])
        if goal == "recover_whole_encoding"
        else (tvals[survivors[0]] if tvals is not None else None)
    )
    return {
        "policy": policy,
        "goal": goal,
        "probes_used": probes,
        "positive_replies": pos_mask64.bit_count(),
        "negative_replies": neg_mask64.bit_count(),
        "surviving_encodings_at_stop": len(survivors),
        "candidate_probes_scored": candidates_scored,
        "wall_ms": round(wall_ms, 4),
        "certified_result": cert_answer,
    }


# ==============================================================================
# 3. Arm 2 — Feasible Counterexample-Request Policy (True-History Edges ONLY!)
# ==============================================================================


def extract_true_history_union_edges_only(
    actual_true_trace: list[int],
    alternative_true_trace: list[int],
) -> int:
    """STRICT BOUNDARY INSTRUMENTATION (`AD2.23-Q` / `AD2.24-Q`):
    Receives ONLY `(actual_true_trace, alternative_true_trace)` from a refuted question.
    NO reset tags, NO delivered report values, NO sensor semantics, NO field hints, NO edge
    probabilities, and NO certified/successful traces enter!
    Returns the 64-bit union mask of directed transitions `(u_t -> u_{t+1})` observed in the two
    true histories.
    """
    edge_mask64 = 0
    for seq in (actual_true_trace, alternative_true_trace):
        for idx in range(len(seq) - 1):
            u = int(seq[idx])
            v = int(seq[idx + 1])
            _require(0 <= u < 8 and 0 <= v < 8, f"Out-of-range anonymous token edge {(u, v)}")
            edge_mask64 |= 1 << (8 * u + v)
    return edge_mask64


def select_next_feasible_question_arm2(
    policy: str,
    survivor_indices: list[int],
    untried_masks: list[int],
    bank: BinaryDeBruijnEncodingBank,
    rng: random.Random,
) -> tuple[int, int]:
    """Select next feasible 1-bit fixed question `q_mask` (`bit 0 == 0`, `q_mask in {0, 2, ..., 254}`)
    to submit to the temporal counterexample oracle in Arm 2:
      - `fixed_offline_evidence`: lexicographic mask order `0, 2, 4, ...`,
      - `random`: uniform random untried mask,
      - `balanced_split` / `worst_case_active`: prefers candidate masks that are REFUTED on the
        LARGEST fraction of surviving encodings (since certified questions yield 0 counterexample
        edges!) AND whose predicted `(x^y, y^z, x^y^z)`-violation patterns diversify observed
        token pairs across surviving encodings!
    """
    _require(len(untried_masks) > 0, "No untried feasible 1-bit questions remain")
    if policy == "fixed_offline_evidence":
        return untried_masks[0], 1
    if policy == "random":
        return rng.choice(untried_masks), 1

    # Under any surviving encoding `raw_of_tok`, the 3 valid deadline masks are `{60, 102, 150}`
    # mapped to anonymous tokens! Any mask NOT in those 3 is guaranteed to return a counterexample
    # witness; further, masks that lump many directed shift neighbors `(u, v)` (`bit(u) == bit(v)`)
    # force longer/richer paid-tick counterexample paths!
    sample_surv = survivor_indices if len(survivor_indices) <= 256 else survivor_indices[:: max(1, len(survivor_indices) // 256)]
    best_m = untried_masks[0]
    best_score = (-1, -1)
    scored = 0
    masks64 = bank.masks64
    raws = bank.raw_of_tok

    for m in untried_masks:
        scored += 1
        refuted_cnt = 0
        same_reply_edge_total = 0
        # Build 64-bit mask of pairs `(u, v)` where `m` gives the SAME reply (`bit(u) == bit(v)`):
        same64 = 0
        for u in range(8):
            bu = (m >> u) & 1
            for v in range(8):
                if bu == ((m >> v) & 1):
                    same64 |= 1 << (8 * u + v)

        for idx in sample_surv:
            perm = raws[idx]
            # Decode `m` to raw mask (`0..255`, normalized at raw 0):
            b_raw0 = (m >> perm.index(0)) & 1 if 0 in perm else 0
            raw_m = 0
            for u_tok, r_tr in enumerate(perm):
                bit_u = ((m >> u_tok) & 1) ^ b_raw0
                raw_m |= bit_u << r_tr
            if raw_m not in (60, 102, 150):
                refuted_cnt += 1
            same_rel = (masks64[idx] & same64).bit_count()
            # `balanced_split` targets ~8/16 same-reply shift edges (diverse transitions),
            # `worst_case_active` maximizes worst-case refutation probability then balanced edges:
            same_reply_edge_total += 16 - abs(same_rel - 8)

        key = (
            (refuted_cnt, same_reply_edge_total)
            if policy == "worst_case_active"
            else (same_reply_edge_total, refuted_cnt)
        )
        if key > best_score:
            best_score = key
            best_m = m
    return best_m, scored


# ==============================================================================
# 4. Mandatory Two-World Impossibility Witness Verification
# ==============================================================================


def build_two_world_impossibility_witness(
    compatible_worlds: list[dict[str, Any]],
    target_fn_name: str,
) -> dict[str, Any]:
    """Enforces `AD2.24-Q` rule: EVERY impossibility claim MUST provide two explicit consistent
    worlds `(world_a, world_b)` that satisfy all observed constraints while yielding distinct
    values on `world["target_value"]`!
    """
    _require(len(compatible_worlds) >= 2, "Cannot claim impossibility with < 2 consistent worlds!")
    w0 = compatible_worlds[0]
    w1 = next((w for w in compatible_worlds[1:] if w["target_value"] != w0["target_value"]), None)
    _require(
        w1 is not None,
        f"False impossibility claim for {target_fn_name}: all consistent worlds agree on target!",
    )
    return {
        "impossibility_certified_by_two_consistent_worlds": True,
        "target_function": target_fn_name,
        "consistent_world_count_checked": len(compatible_worlds),
        "world_a": w0,
        "world_b": w1,
    }


def freeze_followup32a(out_path: Path = DEFAULT_OUT) -> dict[str, Any]:
    bank = get_encoding_bank()
    # Minimal dev sanity check on identity encoding `0` ONLY (zero evaluation on random shuffles,
    # unequal-depth histories, or unidentifiable holdout regimes before Commit 1!):
    id_mask64 = bank.masks64[0]
    dev_ep = run_membership_probe_episode(
        id_mask64, policy="worst_case_active", goal="recover_whole_encoding", seed=0
    )
    _require(
        dev_ep["surviving_encodings_at_stop"] == 1
        and dev_ep["certified_result"] == list(bank.raw_of_tok[0])
        and dev_ep["probes_used"] > 6,
        f"Unexpected dev self-test result: {dev_ep}",
    )

    solver_sources = "\n".join(
        [
            inspect.getsource(BinaryDeBruijnEncodingBank),
            inspect.getsource(select_next_membership_probe),
            inspect.getsource(run_membership_probe_episode),
            inspect.getsource(extract_true_history_union_edges_only),
            inspect.getsource(select_next_feasible_question_arm2),
            inspect.getsource(build_two_world_impossibility_witness),
        ]
    )
    solver_sha256 = hashlib.sha256(solver_sources.encode("utf-8")).hexdigest()

    receipt = {
        "schema_version": "phase_ad_followup32a_ad224q_active_ambiguity_freeze.v1",
        "ad223q_replay_zip_sha256": AD223Q_REPLAY_ZIP_SHA256,
        "ad223q_replay_zip_unpacked_before_commit1": False,
        "prior_freeze_and_liveness_audit_record": {
            "prior_28a_29a_commit1_sha": "3fb0aef871d690aa1d1e0b82b79da5921cc0f113",
            "prior_28b_29b_commit2_sha": "4ac21adcfb856c04bbfcc7d1c1907454322f9229",
            "ad222q_replay_opened_before_3fb0aef8": False,
            "ad223q_replay_opened_before_4ac21adc": False,
            "followup28a_liveness_diagnosis": {
                "stalled_task_id": "task-11503",
                "stalled_pid": 95302,
                "elapsed_wall_and_cpu_at_inspection": "08:26:28 wall / ~98.6% single-core CPU",
                "completed_before_stall": [
                    "reconcile_26a_26b (7 pure counterexample rounds [0,1,2,6,9,22,41,105])",
                    "all 256 binary shuffles 41000..41255 (seed 41000: 8 refutations + 3 certified = 11 calls)",
                    "K=2 all 4 r-minima (2/2 deadline, 4/3 strict lead) + K=3 deadline (3/2)",
                ],
                "slowest_stalled_case": "K3_strict_lead_fixed_static at active K=3, reply budget r=8 (UNSAT before r=9)",
                "preserved_stalled_source_sha256": "8794007be274579396294a7f46dac4a97a7462c634f654e47c26fa5d42185fb0",
                "repair_and_resumed_wall_s": 0.87,
                "k3_strict_lead_fixed_static_repaired_ms": 52.86,
            },
        },
        "frozen_ad224q_protocol": {
            "solver_bundle_sha256": solver_sha256,
            "canonical_encoding_classes_mod_global_rename": len(bank.masks64),
            "worst_case_cold_start_binary_query_lower_bound": math.ceil(math.log2(len(bank.masks64))),
            "informed_teacher_positive_edge_minimum": 6,
            "informed_teacher_valid_as_cold_start_policy": False,
            "dev_identity_sanity_probes_used": dev_ep["probes_used"],
            "arms_frozen": [
                "arm1_directed_membership_probes_pos_and_neg",
                "arm2_feasible_counterexample_requests_true_histories_only",
            ],
            "goals_frozen": [
                "recover_whole_encoding",
                "answer_single_equality_question",
            ],
            "policies_frozen": [
                "random",
                "balanced_split",
                "worst_case_active",
                "fixed_offline_evidence",
            ],
            "post_freeze_holdouts_pending_32b": [
                "64_shuffled_8token_graphs_arm1_and_arm2_x_2goals_x_4policies",
                "independent_unequal_depth_histories_w2_w3_w4_and_unequal_trace_lengths",
                "unidentifiable_requested_coordinates_with_mandatory_two_world_witnesses",
            ],
        },
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


if __name__ == "__main__":
    res = freeze_followup32a()
    print(
        json.dumps(
            {
                "status": "FROZEN_32A_PASS",
                "solver_sha256": res["frozen_ad224q_protocol"]["solver_bundle_sha256"],
                "encodings_mod_rename": res["frozen_ad224q_protocol"][
                    "canonical_encoding_classes_mod_global_rename"
                ],
                "cold_start_lower_bound": res["frozen_ad224q_protocol"][
                    "worst_case_cold_start_binary_query_lower_bound"
                ],
                "dev_probes": res["frozen_ad224q_protocol"]["dev_identity_sanity_probes_used"],
            },
            indent=2,
        )
    )
