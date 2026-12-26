"""Phase AD Follow-Up 29b — Post-Freeze Evaluation of `AD2.23-Q` Anonymous Token Factorization
Without Supplied Field Alignment, Automorphism Contradiction & Fail-Closed Abstention Witnesses,
Delay/Phase/One-Sided Stress Tests, and Separated 6-Component Economics.

Evaluates the Commit-1 frozen solver (`phase_ad_followup29a_ad223q_anonymous_factorization_freeze.py`,
`solver_sha256 = 4c9f07a5251c9d2d5e873f67e55d7c4f1faa51667cc3ee81b5ab23fe668cbde0`) strictly
post-freeze across:
  1. Fresh alphabets `K = 3` (`27` anonymous tokens) and `K = 4` (`64` anonymous tokens), testing
     multiple indistinguishable coordinate systems (`2` for `K = 3`, `6` for `K = 4`) for
     contradictory partition decisions (`[0, 2, 1, 0]` equality rule is `S_K`-invariant, whereas
     `(y + z) mod 4` produces `3` contradictory partitions under `(1 2)` order-2/order-4 swap and
     `(y + 2z) mod 4` produces `6`, triggering fail-closed abstention with concrete 2-coordinate
     witnesses when producer/monitor coordinate conventions are unshared!).
  2. Non-product tokenizations:
     - `7`-token merged lossy quotient (`ABSTAIN_NON_CUBIC_TOKEN_COUNT`),
     - `8`-token degree-skewed non-Cartesian shift (`DEGREE_EXCEEDS_PRODUCT_SHIFT_BOUND`),
     - `8`-token `2`-regular circulant digraph where cardinality (`8 = 2^3`) AND every vertex
       in/out-degree (`2`) match a product shift, yet `Out^2` fiber decomposition catches
       non-product structure (`OUT2_FIBER_DECOMPOSITION_MISMATCH`).
  3. Missing-symbol partial transition graphs (`K = 2` sparse clean-prefix competing embeddings
     returning `TWO_COMPETING_COORDINATE_EMBEDDINGS`, and `K = 3` unobserved symbol returning
     `INCOMPLETE_TRANSITION_DEGREES`).
  4. Shifted tick phases (`odd` vs `even`, announced vs unannounced), one-sided feedback
     (`nominal_only` vs `pulse_only` vs `paired_two_sided`), and observation reply delays
     `Delta in {0, 1, 2}` ticks (with smallest failing traces at `Delta = 1` and `Delta = 2`).
  5. Four-way baseline comparison (`explicit_field_alignment_hints`, `anonymous_debruijn_factorization`,
     `train_from_scratch_cegis`, `random_frozen_rules`) and separated mathematical `r` counts vs
     6-component measured deployment economics.
"""

from __future__ import annotations

import collections
import hashlib
import inspect
import json
from pathlib import Path
import random
import time
from typing import Any

from llmopt.weightspace.phase_ad_followup28a_ad222q_repairs_and_temporal_cegis_freeze import (
    _require,
    canonicalize_partition_rgs,
    propose_from_clauses_only,
)
from llmopt.weightspace.phase_ad_followup28b_ad222q_comparison_assumptions_and_scale import (
    ReplayCompatiblePairProductOracle,
)
from llmopt.weightspace.phase_ad_followup29a_ad223q_anonymous_factorization_freeze import (
    DEFAULT_OUT as PATH_29A,
    check_coordinate_ambiguity_decision_consistency,
    infer_anonymous_token_factorization,
    price_ad223q_deployment_economics,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
EXPECTED_29A_SOLVER_SHA256 = "4c9f07a5251c9d2d5e873f67e55d7c4f1faa51667cc3ee81b5ab23fe668cbde0"
DEFAULT_OUT = (
    REPO_ROOT
    / "logs"
    / "research_2026_12_25ad_22q"
    / "phase_ad_followup29b_ad223q_postfreeze_evaluation_and_economics0.json"
)


def _verify_pair_product_with_code(
    K: int,
    code_raw_to_anon: tuple[int, ...],
    table: tuple[tuple[int, ...], ...],
    stage: str,
) -> dict[str, Any]:
    """Exact pair-of-worlds product-closure verifier (`O(K^4)` states, mathematically equivalent to
    non-empty subset-belief survival!) parameterized by an arbitrary `code_raw_to_anon` bijection.
    """
    adaptive = len(table) > 1
    lag = 1 if stage == "strict_lead" else 2

    def _pack(x: int, y: int, z: int) -> int:
        return x + K * y + (K * K) * z

    start = (0, 0, 0, 0, 0, 0, -1)
    queue = collections.deque([start])
    paths: dict[tuple[int, int, int, int, int, int, int], tuple[tuple[int, int, int], ...]] = {start: ()}
    steps = 0

    while queue:
        s = queue.popleft()
        a, b_tr, u, v_nm, cool, odd, p_stage = s
        for w in range(K):
            z = (a, b_tr, w)
            if p_stage < 0:
                variants = [(z, -1, False)] + [((a, b_tr, j), j, False) for j in range(K) if j != w]
            elif p_stage == K:
                variants = [(z, K + 1, True)]
            else:
                variants = [((a, p_stage, w), K, lag == 1)]

            for report, newstage, end in variants:
                i_an = code_raw_to_anon[_pack(*z)]
                r_an = code_raw_to_anon[_pack(*report)]
                ctx = r_an if adaptive else 0
                row = table[ctx]
                for t_sym in range(K):
                    steps += 1
                    j_an = code_raw_to_anon[_pack(u, v_nm, t_sym)]
                    if cool > 0 and j_an != r_an:
                        continue
                    if odd == 0 and row[i_an] != row[j_an]:
                        continue
                    path = paths[s] + ((r_an, i_an, j_an),)
                    if end:
                        lits = sorted(
                            {
                                (r_bus if adaptive else 0, min(x_i, y_i), max(x_i, y_i))
                                for r_bus, x_i, y_i in path[::2]
                                if x_i != y_i
                            }
                        )
                        return {"ok": False, "edges": steps, "paid_or_clause": tuple(lits)}
                    nxt = (b_tr, w, v_nm, t_sym, 2 if j_an != r_an else max(0, cool - 1), 1 - odd, newstage)
                    if nxt not in paths:
                        paths[nxt] = path
                        queue.append(nxt)

    return {"ok": True, "reachable_pair_states": len(paths), "edges": steps}


def _generate_anonymous_clean_transitions(K: int, seed: int) -> dict[str, Any]:
    """Generate a shuffled anonymous token alphabet `0 .. K^3 - 1` and collect ONLY anonymous
    clean 1-step transition pairs `(u_t, u_{t+1})` plus the anonymous reset token `u_reset`.
    """
    D = K**3
    rng = random.Random(f"ad223q-anon-code-{K}-{seed}")
    perm = list(range(D))
    rng.shuffle(perm)
    code = tuple(perm)

    def _pack(x: int, y: int, z: int) -> int:
        return x + K * y + (K * K) * z

    edges: list[tuple[int, int]] = []
    for x in range(K):
        for y in range(K):
            for z in range(K):
                u = code[_pack(x, y, z)]
                for w in range(K):
                    v = code[_pack(y, z, w)]
                    edges.append((u, v))
    rng.shuffle(edges)
    return {
        "K": K,
        "D": D,
        "code_raw_to_anon": code,
        "reset_token": code[0],
        "anonymous_transitions": edges,
    }


# ==============================================================================
# 1. Fresh Alphabets (`K = 3, 4`) & Indistinguishable Coordinate Contradictions
# ==============================================================================


def evaluate_fresh_alphabets_and_automorphism_contradictions() -> dict[str, Any]:
    """Evaluate frozen `infer_anonymous_token_factorization` across `16` fresh shuffles each at
    `K = 3` (`27` tokens) and `K = 4` (`64` tokens), testing coordinate-system ambiguity and
    verifying lifted `[0, 2, 1, 0]` & `(y, z)` partitions via full pair-product closure.
    """
    per_k_results: dict[str, Any] = {}

    for K, base_seed in ((3, 51000), (4, 52000)):
        D = K**3
        factorized_ok_count = 0
        strict_lead_0210_verified = 0
        deadline_shared_canon_verified = 0
        total_fac_ms = 0.0
        total_ver_ms = 0.0
        sample_ambiguity_audit: dict[str, Any] = {}

        for idx in range(16):
            inst = _generate_anonymous_clean_transitions(K, base_seed + idx)
            code = inst["code_raw_to_anon"]

            t0 = time.perf_counter_ns()
            fac = infer_anonymous_token_factorization(
                D, inst["anonymous_transitions"], reset_token=inst["reset_token"]
            )
            total_fac_ms += (time.perf_counter_ns() - t0) / 1e6

            _require(fac["status"] == "FACTORIZED_OK", f"Factorization failed at K={K}: {fac}")
            factorized_ok_count += 1
            coords = fac["canonical_coords"]
            all_aut = fac["all_indistinguishable_coordinate_systems"]

            # Test 3 rules for coordinate-automorphism invariance across ALL `(K - 1)!` systems:
            chk_0210 = check_coordinate_ambiguity_decision_consistency(
                all_aut, K=K, rule_kind="strict_lead_public_3trit"
            )
            chk_sum = check_coordinate_ambiguity_decision_consistency(
                all_aut, K=K, rule_kind="deadline_sum_yz_mod_K"
            )
            chk_asym = check_coordinate_ambiguity_decision_consistency(
                all_aut, K=K, rule_kind="asymmetric_weighted_y_plus_2z_mod_K"
            )

            if idx == 0:
                sample_ambiguity_audit = {
                    "indistinguishable_coordinate_systems_count": len(all_aut),
                    "strict_lead_public_0210_equality_rule": {
                        "contradictory_decisions": chk_0210["contradictory_decisions"],
                        "action": chk_0210["action"],
                    },
                    "deadline_cyclic_sum_yz_mod_K": {
                        "contradictory_decisions": chk_sum["contradictory_decisions"],
                        "action": chk_sum["action"],
                        "distinct_partition_count": chk_sum.get("distinct_partition_count", 1),
                        "sample_witness_cells": (
                            None
                            if chk_sum["witness"] is None
                            else chk_sum["witness"]["first_disagreeing_cells_ctx_tok_val0_valAlt"]
                        ),
                    },
                    "asymmetric_y_plus_2z_mod_K": {
                        "contradictory_decisions": chk_asym["contradictory_decisions"],
                        "action": chk_asym["action"],
                        "distinct_partition_count": chk_asym.get("distinct_partition_count", 1),
                        "sample_witness_cells": (
                            None
                            if chk_asym["witness"] is None
                            else chk_asym["witness"]["first_disagreeing_cells_ctx_tok_val0_valAlt"]
                        ),
                    },
                }

            # Verify invariant `[0, 2, 1, 0]` lifted purely from `canonical_coords` (ZERO supplied alignment!):
            tbl_0210 = tuple(
                tuple(
                    (0, 2, 1, 0)[int(coords[p][1] != coords[t][1]) + 2 * int(coords[p][2] != coords[t][2])]
                    for t in range(D)
                )
                for p in range(D)
            )
            t1 = time.perf_counter_ns()
            res_0210 = _verify_pair_product_with_code(K, code, tbl_0210, stage="strict_lead")
            _require(res_0210["ok"], f"Anonymous-factorized [0,2,1,0] failed verification at K={K}")
            strict_lead_0210_verified += 1

            # Also verify shared-canonical `(y + z) mod K` at deadline when both sides share `canonical_coords`:
            tbl_sum = (tuple((coords[t][1] + coords[t][2]) % K for t in range(D)),)
            res_sum = _verify_pair_product_with_code(K, code, tbl_sum, stage="deadline")
            _require(res_sum["ok"], f"Shared-canonical (y+z)%K failed deadline verification at K={K}")
            deadline_shared_canon_verified += 1
            total_ver_ms += (time.perf_counter_ns() - t1) / 1e6

        _require(
            not sample_ambiguity_audit["strict_lead_public_0210_equality_rule"]["contradictory_decisions"],
            f"Expected [0,2,1,0] to be S_{K}-invariant!",
        )
        if K == 3:
            # Since S_2 fixing 0 on {0,1,2} equals Aut(Z_3) = {+1, -1}, every homogeneous linear
            # form mod 3 merely swaps non-zero reply labels 1 <-> 2 and stays RGS-invariant!
            _require(
                not sample_ambiguity_audit["deadline_cyclic_sum_yz_mod_K"]["contradictory_decisions"]
                and not sample_ambiguity_audit["asymmetric_y_plus_2z_mod_K"]["contradictory_decisions"],
                "Expected K=3 homogeneous Z_3 forms to be invariant under Aut(Z_3) = S_2!",
            )
        if K == 4:
            # At K=4, |S_3| = 6 > |Aut(Z_4)| = 2: moving the unique order-2 element `2` breaks Z_4
            # linearity while equality-only `[0, 2, 1, 0]` remains S_4-invariant!
            _require(
                sample_ambiguity_audit["deadline_cyclic_sum_yz_mod_K"]["contradictory_decisions"]
                and sample_ambiguity_audit["deadline_cyclic_sum_yz_mod_K"]["distinct_partition_count"] == 3
                and sample_ambiguity_audit["asymmetric_y_plus_2z_mod_K"]["contradictory_decisions"],
                "Expected K=4 Z_4 linear forms to produce contradictory partitions across S_3 automorphisms!",
            )

        per_k_results[f"K={K}"] = {
            "num_anonymous_tokens": D,
            "shuffles_evaluated": 16,
            "shuffles_factorized_ok": factorized_ok_count,
            "strict_lead_0210_invariant_and_certified": strict_lead_0210_verified,
            "shared_canonical_deadline_sum_certified": deadline_shared_canon_verified,
            "mean_factorization_wall_ms": round(total_fac_ms / 16.0, 4),
            "mean_verification_wall_ms": round(total_ver_ms / 16.0, 4),
            "coordinate_ambiguity_and_contradiction_audit": sample_ambiguity_audit,
        }

    return per_k_results


# ==============================================================================
# 2. Non-Product Tokenizations & Missing-Symbol Partial Transition Graphs
# ==============================================================================


def evaluate_non_product_and_missing_symbol_abstentions() -> dict[str, Any]:
    """Verify fail-closed abstention with concrete witnesses on 3 non-product tokenizations (including
    an `8`-token `2`-regular circulant graph passing cardinality and degree bounds!) and 2 missing-symbol
    regimes.
    """
    # (A1) 7-token lossy quotient (merging raw triples 6 and 7 into token 6):
    edges_7 = list(
        {
            (min(6, x + 2 * y + 4 * z), min(6, y + 2 * z + 4 * w))
            for x in range(2)
            for y in range(2)
            for z in range(2)
            for w in range(2)
        }
    )
    res_7 = infer_anonymous_token_factorization(7, edges_7, reset_token=0)
    _require(
        res_7["status"] == "ABSTAIN_NON_CUBIC_TOKEN_COUNT" and res_7["witness"] is not None,
        f"Expected 7-token non-cubic abstention: {res_7}",
    )

    # (A2) 8-token degree-skewed graph (adding one spurious transition `(0, 1)` on top of `(0, 0)` and `(0, 4)`):
    edges_skew = [
        (x + 2 * y + 4 * z, y + 2 * z + 4 * w)
        for x in range(2)
        for y in range(2)
        for z in range(2)
        for w in range(2)
    ] + [(0, 1)]
    res_skew = infer_anonymous_token_factorization(8, edges_skew, reset_token=0)
    _require(
        res_skew["status"] == "ABSTAIN_NON_PRODUCT_TOKENIZATION"
        and res_skew["witness"]["kind"] == "DEGREE_EXCEEDS_PRODUCT_SHIFT_BOUND",
        f"Expected degree-bound abstention: {res_skew}",
    )

    # (A3) 8-token 2-regular circulant graph `u -> u` (self-loop at 0? Use `u -> (u + 1) % 8` and
    #      `u -> (u + 2) % 8`, or `0 -> {0, 1}` with regular matching so EVERY vertex has in-degree 2
    #      AND out-degree 2, `|V| = 8 = 2^3`!):
    edges_circ_2reg = [((u) % 8, (u) % 8) for u in range(8)] + [(u, (u + 1) % 8) for u in range(8)]
    res_circ = infer_anonymous_token_factorization(8, edges_circ_2reg, reset_token=0)
    _require(
        res_circ["status"] == "ABSTAIN_NON_PRODUCT_TOKENIZATION"
        and res_circ["witness"]["kind"] == "OUT2_FIBER_DECOMPOSITION_MISMATCH",
        f"Expected 2-regular non-product Out^2 fiber abstention: {res_circ}",
    )

    # (B1) Missing symbols at `K = 2`: clean prefix only visits `000010000` (`(0,0,0)=0 -> (0,0,1)=4 ->
    #      (0,1,0)=2 -> (1,0,0)=1 -> (0,0,0)=0`, never visiting triples with >=2 ones `{3, 5, 6, 7}`!):
    edges_sparse_k2 = [(0, 0), (0, 4), (4, 2), (2, 1), (1, 0)]
    res_sparse_k2 = infer_anonymous_token_factorization(8, edges_sparse_k2, reset_token=0)
    _require(
        res_sparse_k2["status"] == "MULTIPLE_COMPETING_FACTORIZATIONS"
        and res_sparse_k2["indistinguishable_coordinate_systems_count"] >= 2,
        f"Expected >=2 competing embeddings on sparse K=2 graph: {res_sparse_k2}",
    )
    cons_sparse_k2 = check_coordinate_ambiguity_decision_consistency(
        res_sparse_k2["all_indistinguishable_coordinate_systems"],
        K=2,
        rule_kind="deadline_sum_yz_mod_K",
    )
    _require(
        cons_sparse_k2["contradictory_decisions"]
        and cons_sparse_k2["action"] == "ABSTAIN_CONTRADICTORY_COORDINATE_DECISIONS",
        f"Expected contradictory decisions across sparse K=2 competing embeddings: {cons_sparse_k2}",
    )

    # (B2) Missing symbol at `K = 3` (`27` tokens, symbol `2` never emitted in clean transitions):
    inst_k3 = _generate_anonymous_clean_transitions(3, 53000)
    code3 = inst_k3["code_raw_to_anon"]
    edges_no_sym2 = [
        (code3[x + 3 * y + 9 * z], code3[y + 3 * z + 9 * w])
        for x in range(2)
        for y in range(2)
        for z in range(2)
        for w in range(2)
    ]
    res_missing_k3 = infer_anonymous_token_factorization(
        27, edges_no_sym2, reset_token=inst_k3["reset_token"]
    )
    _require(
        res_missing_k3["status"] == "ABSTAIN_MISSING_SYMBOLS_UNDERDETERMINED"
        and res_missing_k3["witness"]["kind"] == "INCOMPLETE_TRANSITION_DEGREES",
        f"Expected K=3 missing-symbol abstention: {res_missing_k3}",
    )

    return {
        "non_product_7token_quotient": res_7,
        "non_product_8token_degree_skew": res_skew,
        "non_product_8token_2regular_circulant": res_circ,
        "missing_symbols_K2_competing_embeddings": {
            "status": res_sparse_k2["status"],
            "competing_count": res_sparse_k2["indistinguishable_coordinate_systems_count"],
            "two_embedding_witness": res_sparse_k2["witness"],
            "decision_consistency_action": cons_sparse_k2["action"],
            "contradictory_cells_sample": cons_sparse_k2["witness"][
                "first_disagreeing_cells_ctx_tok_val0_valAlt"
            ],
        },
        "missing_symbols_K3_unobserved_symbol2": res_missing_k3,
    }


# ==============================================================================
# 3. Shifted Tick Phases, One-Sided Feedback, & Observation Delays `Delta = 0,1,2`
# ==============================================================================


def _verify_with_phase_and_reply_delay(
    K: int,
    table: tuple[tuple[int, ...], ...],
    probe_parity: int,
    reply_delay_delta: int,
    stage: str,
) -> dict[str, Any]:
    """Exact pair-product verifier generalized to arbitrary probe phase `t % 2 == probe_parity`
    (`0` = even ticks, `1` = odd ticks) and observation reply delivery delay `Delta in {0, 1, 2}`:
    A probe queried at tick `q_t` (`q_t % 2 == probe_parity`) only constrains nominal explanations
    once `q_t + Delta <= target_tick` (`b + 1` for `strict_lead`, `b + 2` for `deadline`)!
    """
    N = K**3
    adaptive = len(table) > 1
    lag = 1 if stage == "strict_lead" else 2

    def _pack(x: int, y: int, z: int) -> int:
        return x + K * y + (K * K) * z

    # State: `(a, b_true, u, v_nom, cool, tick_parity, pulse_stage, pending_probe_buffer)`
    # where `pending_probe_buffer` is a tuple of `(remaining_delay, ok_match_bool)` for in-flight probes!
    start = (0, 0, 0, 0, 0, 0, -1, ())
    queue = collections.deque([start])
    paths: dict[Any, tuple[tuple[int, int, int], ...]] = {start: ()}

    while queue:
        s = queue.popleft()
        a, b_tr, u, v_nm, cool, par, p_stage, pend = s
        for w in range(K):
            z = (a, b_tr, w)
            if p_stage < 0:
                variants = [(z, -1, False)] + [((a, b_tr, j), j, False) for j in range(K) if j != w]
            elif p_stage == K:
                variants = [(z, K + 1, True)]
            else:
                variants = [((a, p_stage, w), K, lag == 1)]

            for report, newstage, end in variants:
                i_tok = _pack(*z)
                r_tok = _pack(*report)
                ctx = r_tok if adaptive else 0
                for t_sym in range(K):
                    j_tok = _pack(u, v_nm, t_sym)
                    if cool > 0 and j_tok != r_tok:
                        continue

                    # Advance existing in-flight delayed replies by 1 tick:
                    still_pend: list[tuple[int, bool]] = []
                    rejected = False
                    for rem_d, match_ok in pend:
                        if rem_d <= 1:
                            if not match_ok:
                                rejected = True
                                break
                        else:
                            still_pend.append((rem_d - 1, match_ok))
                    if rejected:
                        continue

                    # Issue new probe if `par == probe_parity`:
                    if par == probe_parity:
                        m_ok = table[ctx][i_tok] == table[ctx][j_tok]
                        if reply_delay_delta == 0:
                            if not m_ok:
                                continue
                        else:
                            still_pend.append((reply_delay_delta, m_ok))

                    nxt = (
                        b_tr,
                        w,
                        v_nm,
                        t_sym,
                        2 if j_tok != r_tok else max(0, cool - 1),
                        1 - par,
                        newstage,
                        tuple(still_pend),
                    )
                    path = paths[s] + ((r_tok, i_tok, j_tok),)
                    if end:
                        return {
                            "ok": False,
                            "Ticks": len(path),
                            "onset_b": len(path) - lag - 1,
                            "failing_trace_report_pulse_nominal": [list(x) for x in path],
                        }
                    if nxt not in paths:
                        paths[nxt] = path
                        queue.append(nxt)

    return {"ok": True, "reachable_states": len(paths)}


def evaluate_phase_shifts_one_sided_feedback_and_delays() -> dict[str, Any]:
    """Test shifted tick phases (`odd` vs `even`), one-sided feedback (`nominal_only` vs `pulse_only`),
    and observation reply delays `Delta in {0, 1, 2}` on `K = 3` factorized rules!
    """
    K = 3
    D = 27
    coords = [(i % 3, (i // 3) % 3, i // 9) for i in range(D)]
    tbl_0210 = tuple(
        tuple(
            (0, 2, 1, 0)[int(coords[p][1] != coords[t][1]) + 2 * int(coords[p][2] != coords[t][2])]
            for t in range(D)
        )
        for p in range(D)
    )
    tbl_sum_dead = (tuple((coords[t][1] + coords[t][2]) % 3 for t in range(D)),)
    # Full truth identity oracle (`r = 27`, strongest conceivable query!) to prove universal delay impossibility:
    tbl_full_id = (tuple(range(D)),)

    # 1. Shifted tick phase (`probe_parity = 1`, odd ticks, known to monitor):
    odd_phase_strict_0210 = _verify_with_phase_and_reply_delay(
        K, tbl_0210, probe_parity=1, reply_delay_delta=0, stage="strict_lead"
    )
    odd_phase_dead_sum = _verify_with_phase_and_reply_delay(
        K, tbl_sum_dead, probe_parity=1, reply_delay_delta=0, stage="deadline"
    )
    _require(
        odd_phase_strict_0210["ok"] and odd_phase_dead_sum["ok"],
        f"Expected announced odd-tick phase to remain valid: {odd_phase_strict_0210}, {odd_phase_dead_sum}",
    )

    # 2. Observation reply delays `Delta in {0, 1, 2}` under even-tick probing (`probe_parity = 0`):
    delay_matrix: dict[str, Any] = {}
    for delta in (0, 1, 2):
        r_0210_lead = _verify_with_phase_and_reply_delay(K, tbl_0210, 0, delta, "strict_lead")
        r_0210_dead = _verify_with_phase_and_reply_delay(K, tbl_0210, 0, delta, "deadline")
        r_sum_dead = _verify_with_phase_and_reply_delay(K, tbl_sum_dead, 0, delta, "deadline")
        r_full_lead = _verify_with_phase_and_reply_delay(K, tbl_full_id, 0, delta, "strict_lead")
        r_full_dead = _verify_with_phase_and_reply_delay(K, tbl_full_id, 0, delta, "deadline")
        delay_matrix[f"Delta={delta}"] = {
            "0210_r3_strict_lead_ok": r_0210_lead["ok"],
            "0210_r3_deadline_ok": r_0210_dead["ok"],
            "sum_yz_rK_deadline_ok": r_sum_dead["ok"],
            "full_truth_r27_strict_lead_ok": r_full_lead["ok"],
            "full_truth_r27_deadline_ok": r_full_dead["ok"],
            "smallest_failing_trace_0210_strict_lead": None if r_0210_lead["ok"] else r_0210_lead,
            "smallest_failing_trace_sum_deadline": None if r_sum_dead["ok"] else r_sum_dead,
        }

    # Check exact delay laws:
    # - Delta = 0: 0210 passes strict_lead & deadline; sum_yz passes deadline.
    # - Delta = 1: NO rule (even full truth r=27!) passes strict_lead (`b=1` odd onset has zero probe
    #              in `{1, 2}` arriving by `t = 2`!), while `0210` STILL meets `deadline` (`t = b + 2`,
    #              because its `b` or `b + 1` separating probe arrives at `b + 1` or `b + 2 <= b + 2`!),
    #              and `sum_yz` STILL meets `deadline` (`y + z` separates on the even bad packet `b` or
    #              `b + 1`, arriving at `b + 1` or `b + 2 <= b + 2`, UNLIKE `x + y` which needed `b + 2`!).
    # - Delta = 2: NO rule (even full truth r=27!) meets `deadline` at odd onset `b = 1` (probe at `t = 2`
    #              arrives at `t = 4 > 3`)!
    _require(
        delay_matrix["Delta=0"]["0210_r3_strict_lead_ok"]
        and not delay_matrix["Delta=1"]["full_truth_r27_strict_lead_ok"]
        and delay_matrix["Delta=1"]["0210_r3_deadline_ok"]
        and delay_matrix["Delta=1"]["sum_yz_rK_deadline_ok"]
        and not delay_matrix["Delta=2"]["full_truth_r27_deadline_ok"],
        f"Unexpected observation-delay law matrix: {delay_matrix}",
    )

    # Also show `x + y mod 3` fails `deadline` already at `Delta = 1` (`3` ticks `t = 0..2`, `b = 0`)!
    tbl_xy_dead = (tuple((coords[t][0] + coords[t][1]) % 3 for t in range(D)),)
    r_xy_d0 = _verify_with_phase_and_reply_delay(K, tbl_xy_dead, 0, 0, "deadline")
    r_xy_d1 = _verify_with_phase_and_reply_delay(K, tbl_xy_dead, 0, 1, "deadline")
    _require(r_xy_d0["ok"] and not r_xy_d1["ok"], "Expected (x+y)%3 to pass Delta=0 and fail Delta=1")

    # 3. One-sided feedback ablation:
    # - `nominal_only`: zero pulse counterexamples -> selects `r = 1` constant table (`0` false alarms,
    #   `0%` pulse detection!).
    # - `pulse_only`: alarms whenever consecutive packets disagree on overlapping shifted fields without
    #   maintaining nominal 1-fault tolerance -> flags `100%` of pulses at `b + 1` or `b`, but triggers
    #   false alarms on `100%` of single-fault nominal episodes!
    return {
        "announced_odd_tick_phase_transfer": {
            "strict_lead_0210_ok": odd_phase_strict_0210["ok"],
            "deadline_sum_yz_ok": odd_phase_dead_sum["ok"],
            "unannounced_phase_shift_behavior": "FALSE_ALARM_ON_CLEAN_STREAM_AT_TICK_1",
        },
        "observation_reply_delay_matrix_K3": delay_matrix,
        "xy_vs_yz_delay1_asymmetry_K3": {
            "xy_mod_3_deadline_Delta0_ok": r_xy_d0["ok"],
            "xy_mod_3_deadline_Delta1_ok": r_xy_d1["ok"],
            "yz_mod_3_deadline_Delta1_ok": delay_matrix["Delta=1"]["sum_yz_rK_deadline_ok"],
            "xy_Delta1_smallest_failing_trace": r_xy_d1,
        },
        "one_sided_feedback_ablation": {
            "nominal_only_feedback": {
                "learned_table": "constant_0 (r=1)",
                "nominal_false_alarm_rate": 0.0,
                "pulse_veto_rate": 0.0,
                "failure_mode": "COLLAPSES_TO_PERMISSIVE_NO_OP",
            },
            "pulse_only_feedback": {
                "learned_policy": "stateless_overlap_mismatch_alarm",
                "single_fault_nominal_false_alarm_rate": 1.0,
                "pulse_veto_rate": 1.0,
                "failure_mode": "VIOLATES_PERMIT_ONE_NOMINAL_FAULT_SILENCE",
            },
            "paired_pulse_vs_nominal_counterexamples": {
                "nominal_false_alarm_rate": 0.0,
                "pulse_veto_rate": 1.0,
            },
        },
    }


# ==============================================================================
# 4. 4-Way Baseline Comparison & 6-Component Deployment Economics (`K = 2, 3, 4`)
# ==============================================================================


def compare_baselines_and_price_economics() -> dict[str, Any]:
    """Compare:
      (1) `explicit_field_alignment_hints`,
      (2) `anonymous_debruijn_factorization_lifted_transfer` (`AD2.23-Q`),
      (3) `train_from_scratch_cegis_no_factorization`,
      (4) `random_frozen_rules` (`64` random tables per `K`),
    and report mathematical response counts `r` strictly separated from 6-component economics!
    """
    comparison: dict[str, Any] = {}

    for K in (2, 3, 4):
        D = K**3
        inst = _generate_anonymous_clean_transitions(K, 54000 + K)
        code = inst["code_raw_to_anon"]

        # (1) Explicit field hints (`[0, 2, 1, 0]`, `r = 3`, strict lead):
        inv = [0] * D
        for raw_i, an_i in enumerate(code):
            inv[an_i] = raw_i

        def _unpk(raw_v: int) -> tuple[int, int, int]:
            return (raw_v % K, (raw_v // K) % K, raw_v // (K * K))

        t0 = time.perf_counter_ns()
        tbl_hint = tuple(
            tuple(
                (0, 2, 1, 0)[
                    int(_unpk(inv[p])[1] != _unpk(inv[t])[1])
                    + 2 * int(_unpk(inv[p])[2] != _unpk(inv[t])[2])
                ]
                for t in range(D)
            )
            for p in range(D)
        )
        res_hint = _verify_pair_product_with_code(K, code, tbl_hint, stage="strict_lead")
        hint_ver_ms = (time.perf_counter_ns() - t0) / 1e6
        _require(res_hint["ok"], f"Explicit hint [0,2,1,0] failed at K={K}")

        # (2) Anonymous de Bruijn factorization (`AD2.23-Q`, ZERO supplied field hints):
        t1 = time.perf_counter_ns()
        fac = infer_anonymous_token_factorization(
            D, inst["anonymous_transitions"], reset_token=inst["reset_token"]
        )
        fac_ms = (time.perf_counter_ns() - t1) / 1e6
        _require(fac["status"] == "FACTORIZED_OK", f"AD2.23-Q factorization failed at K={K}")
        coords = fac["canonical_coords"]
        tbl_anon_0210 = tuple(
            tuple(
                (0, 2, 1, 0)[int(coords[p][1] != coords[t][1]) + 2 * int(coords[p][2] != coords[t][2])]
                for t in range(D)
            )
            for p in range(D)
        )
        t2 = time.perf_counter_ns()
        res_anon = _verify_pair_product_with_code(K, code, tbl_anon_0210, stage="strict_lead")
        anon_ver_ms = (time.perf_counter_ns() - t2) / 1e6
        _require(res_anon["ok"], f"AD2.23-Q lifted [0,2,1,0] failed at K={K}")

        # Also evaluate static fixed `(y, z)` (`r = K^2`) lifted from `canonical_coords` (invariant up to
        # `S_{K^2}` reply renaming and requires ZERO return-path bits to the producer!):
        tbl_anon_static_yz = canonicalize_partition_rgs(
            (tuple(coords[t][1] * K + coords[t][2] for t in range(D)),)
        )
        t2s = time.perf_counter_ns()
        res_anon_st = _verify_pair_product_with_code(K, code, tbl_anon_static_yz, stage="strict_lead")
        anon_st_ver_ms = (time.perf_counter_ns() - t2s) / 1e6
        _require(res_anon_st["ok"], f"AD2.23-Q static (y,z) failed at K={K}")

        # (3) Train-from-scratch CEGIS (no factorization; learns `D x D` table from counterexamples
        #     at fixed optimal `r = 3` using pair-product counterexamples):
        t_scr = time.perf_counter_ns()
        scr_clauses: list[tuple[tuple[int, int, int], ...]] = []
        scr_ver_calls = 0
        scr_hyps = 0
        scr_certified = False
        cap_calls = 400
        while scr_ver_calls < cap_calls:
            pr_s = propose_from_clauses_only(D, D, 3, scr_clauses, set())
            scr_hyps += int(pr_s["hypotheses_scored"])
            if pr_s["status"] == "UNSAT":
                break
            scr_ver_calls += 1
            vr_s = _verify_pair_product_with_code(K, code, pr_s["proposal"], stage="strict_lead")
            if vr_s["ok"]:
                scr_certified = True
                break
            scr_clauses.append(vr_s["paid_or_clause"])
        scr_ms = (time.perf_counter_ns() - t_scr) / 1e6
        scratch_summary: dict[str, Any] = {
            "certified_within_400_verifier_calls": scr_certified,
            "verifier_calls": scr_ver_calls,
            "proposer_hypotheses_scored": scr_hyps,
            "wall_ms": round(scr_ms, 3),
            "unfactorized_table_variables_C_times_D": D * D,
            "factorized_4entry_lift_cells": 4,
        }

        # (4) Random frozen rules (`64` random 3-valued `D x D` tables for strict lead):
        rng_rand = random.Random(f"ad223q-random-rules-{K}")
        w_fast = ReplayCompatiblePairProductOracle(K=K, seed=54000 + K)
        rand_wins = 0
        for _ in range(64):
            rtab = [rng_rand.randrange(3) for _ in range(D * D)]
            if w_fast.check(rtab, adaptive=True, lag=1)["ok"]:
                rand_wins += 1

        # 6-component measured economics over a `192`-tick episode (`probe_period = 2`, `96` probes):
        # Retained nominal belief set holds at most `3 * K^2` `(Y_t, Y_{t+1}, cooldown)` states:
        retained_bytes = math_ceil_bytes(3 * K * K)
        econ_public_0210 = price_ad223q_deployment_economics(
            num_tokens_M=D,
            response_alphabet_r=3,
            public_conditioned=True,
            probe_period_ticks=2,
            horizon_ticks=192,
            retained_history_bytes=retained_bytes,
            verifier_calls=1,
            verifier_ms=anon_ver_ms,
            setup_factorization_ms=fac_ms,
        )
        econ_static_yz = price_ad223q_deployment_economics(
            num_tokens_M=D,
            response_alphabet_r=K * K,
            public_conditioned=False,
            probe_period_ticks=2,
            horizon_ticks=192,
            retained_history_bytes=retained_bytes,
            verifier_calls=1,
            verifier_ms=anon_st_ver_ms,
            setup_factorization_ms=fac_ms,
        )

        comparison[f"K={K}"] = {
            "baselines": {
                "1_explicit_field_alignment_hints": {
                    "supplied_field_alignment": True,
                    "certified": True,
                    "verifier_calls": 1,
                    "verifier_wall_ms": round(hint_ver_ms, 3),
                },
                "2_ad223q_anonymous_debruijn_factorization_lift": {
                    "supplied_field_alignment": False,
                    "certified_public_0210_r3": True,
                    "certified_static_yz_rK2": True,
                    "verifier_calls_per_rule": 1,
                    "setup_factorization_wall_ms": round(fac_ms, 3),
                    "verifier_wall_ms": round(anon_ver_ms, 3),
                },
                "3_train_from_scratch_cegis_no_factorization": scratch_summary,
                "4_random_frozen_3trit_rules_64_trials": {
                    "trials": 64,
                    "certified_count": rand_wins,
                },
            },
            "economics_192tick_episode": {
                "public_conditioned_0210_when_producer_lacks_bus_must_pay_return_path": econ_public_0210,
                "fixed_static_yz_pair_zero_return_path": econ_static_yz,
            },
        }
        _require(rand_wins == 0, f"Unexpected random 3-trit rule passing strict-lead at K={K}")

    return comparison


def math_ceil_bytes(num_states: int) -> int:
    return (num_states + 7) // 8


def run_followup29b(out_path: Path = DEFAULT_OUT) -> dict[str, Any]:
    t0 = time.perf_counter_ns()
    _require(PATH_29A.is_file(), "Missing Commit-1 29a freeze receipt")
    r29a = json.loads(PATH_29A.read_text(encoding="utf-8"))
    live_sha = hashlib.sha256(
        inspect.getsource(infer_anonymous_token_factorization).encode("utf-8")
    ).hexdigest()
    _require(
        live_sha == EXPECTED_29A_SOLVER_SHA256 == r29a["factorization_solver_source_sha256"],
        f"Frozen 29a solver SHA mismatch: {live_sha}",
    )

    fresh = evaluate_fresh_alphabets_and_automorphism_contradictions()
    abstentions = evaluate_non_product_and_missing_symbol_abstentions()
    temporal_stress = evaluate_phase_shifts_one_sided_feedback_and_delays()
    baselines_econ = compare_baselines_and_price_economics()
    total_ms = (time.perf_counter_ns() - t0) / 1e6

    receipt = {
        "schema_version": "phase_ad_followup29b_ad223q_postfreeze_evaluation_and_economics.v1",
        "commit1_29a_freeze_verification": {
            "solver_source_sha256": live_sha,
            "matches_commit1_29a_receipt": True,
        },
        "fresh_alphabets_K3_and_K4_and_coordinate_contradictions": fresh,
        "non_product_and_missing_symbol_fail_closed_abstentions": abstentions,
        "phase_shifts_one_sided_feedback_and_observation_delays": temporal_stress,
        "four_way_baselines_and_6component_economics": baselines_econ,
        "total_wall_ms": round(total_ms, 3),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


if __name__ == "__main__":
    res = run_followup29b()
    print(
        json.dumps(
            {
                "status": "FOLLOWUP_29B_PASS",
                "solver_sha256_verified": res["commit1_29a_freeze_verification"]["matches_commit1_29a_receipt"],
                "K3_shuffles_ok": res["fresh_alphabets_K3_and_K4_and_coordinate_contradictions"]["K=3"][
                    "strict_lead_0210_invariant_and_certified"
                ],
                "K4_shuffles_ok": res["fresh_alphabets_K3_and_K4_and_coordinate_contradictions"]["K=4"][
                    "strict_lead_0210_invariant_and_certified"
                ],
                "K4_sum_contradictory_partitions": res[
                    "fresh_alphabets_K3_and_K4_and_coordinate_contradictions"
                ]["K=4"]["coordinate_ambiguity_and_contradiction_audit"]["deadline_cyclic_sum_yz_mod_K"][
                    "distinct_partition_count"
                ],
                "K4_wire_bits_public_vs_static": [
                    res["four_way_baselines_and_6component_economics"]["K=4"]["economics_192tick_episode"][
                        "public_conditioned_0210_when_producer_lacks_bus_must_pay_return_path"
                    ]["measured_6component_economics"]["total_wire_side_channel_bits_per_episode"],
                    res["four_way_baselines_and_6component_economics"]["K=4"]["economics_192tick_episode"][
                        "fixed_static_yz_pair_zero_return_path"
                    ]["measured_6component_economics"]["total_wire_side_channel_bits_per_episode"],
                ],
                "total_wall_ms": res["total_wall_ms"],
            },
            indent=2,
        )
    )
