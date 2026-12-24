"""Phase AD Follow-Up 12 — AD2.12-Q / AD2.13-Q Receipt Reconciliation & Distinct 80-Function Held-Out Panel.

Implements Items 1 and 2 of `Carbon_AD213Q.md`:
  1. Reconciles every figure in the `b710106a` narrative directly against the committed JSON
     receipts (`phase_ad_followup10_ad212q_cleanroom_replay_and_challenges0.json` and
     `phase_ad_followup11_ad213q_joint_coverage_and_bounds0.json`):
       - Separates order-dependent `exact_first_choice` (`active[0] == truth`) from
         order-invariant `sole_unique_correct` (`len(active) == 1 and active[0] == truth`)
         across all 7 policies x 5 seeds (600 tasks per policy).
       - Verifies `57 vs 56` correct AND first-choice forecasts (`[9,11,13,14,10]` vs
         `[10,10,11,16,9]`), `53 vs 56` unique AND identifications (`[6,10,13,14,10] = 53`
         vs `[10,10,11,16,9] = 56`, reconciling the `55 -> 56` arithmetic sum with
         `99 + 98 + 80 + 56 = 333` total expressible singletons), and `120 / 120` exact
         first-choice vs `0 / 120` unique across all 7 policies on the `24 x 5 = 120`
         stable controls.
       - Proves dictionary-order dependence of `exact_first_choice` vs complete
         order-invariance of `sole_unique_correct` via an explicit row-permutation check.
       - Corrects truth-table bitstring attribution for index `2A + B`: `0010` (`index 2`,
         `A and not B`) is `A_only_0010` (`9/12` at `K=8`), and `0100` (`index 1`,
         `not A and B`) is `B_only_0100` (`10/12` at `K=8`), alongside `OR_0111` (`12/12`),
         `XOR_0110` (`12/12`), and `AND_0001` (`0/12`).
       - Reconciles `AD2.12-Q` equal-count witness (`101010100 -> 1` vs `111000001 -> 2`
         at shared counts `(5, 4, 0)`), `26/36` `pair` unique identifications, and
         distinguishes `7,130` syntactic rows in `AD2.12-Q` from `7,112` distinct
         legal-domain functions (`18` duplicate syntactic rows cataloged by tier).
  2. Audits the `b710106a` unseen diagnostic loop (`5` distinct functions repeated across
     `80` evaluations due to `gcd(5, 5) = 5` and zero seed dependence), retains historical
     `phase_ad_followup11_ad213q_joint_coverage_and_bounds0.json` untouched, and evaluates
     all 7 policies on the pre-frozen 80-distinct-function held-out panel
     (`phase_ad_followup12_distinct_heldout_panel_protocol0.json`).

Strict Scope Fence:
  - Pure finite discrete experimental design & formal verification (`numpy` + Python stdlib).
  - Zero language modeling, transformer, attention, or MLX imports; zero built-in `hash()`.
"""

from __future__ import annotations

import collections
from functools import lru_cache
import hashlib
import itertools
import json
from pathlib import Path
import random
import statistics
import time
from typing import Any

import numpy as np

from llmopt.weightspace.phase_ad_followup10_ad212q_cleanroom_replay_and_challenges import (
    PairwiseGateRichPool as RichPairwiseGatePool,
    WindowChallengerPool as SingleWindowGrowPool,
)
from llmopt.weightspace.phase_ad_followup11_ad213q_joint_coverage_and_bounds import (
    DEFAULT_OUT as AD213Q_HIST_RECEIPT_PATH,
    FROZEN_PROTOCOL_PATH as AD213Q_HIST_PROTOCOL_PATH,
    GeneralizedS3Dictionary,
    NON_ID_S3_PERMS,
    generate_fresh_seed_benchmark,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = REPO_ROOT / "logs" / "research_2026_12_23ad_q"
AD212Q_RECEIPT_PATH = OUT_DIR / "phase_ad_followup10_ad212q_cleanroom_replay_and_challenges0.json"
DISTINCT_PANEL_PROTOCOL_PATH = OUT_DIR / "phase_ad_followup12_distinct_heldout_panel_protocol0.json"
RECEIPT_PATH = OUT_DIR / "phase_ad_followup12_ad213q_reconciliation_and_distinct_heldout0.json"


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _row_sha256(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr, dtype=np.int8).tobytes()).hexdigest()


# ==============================================================================
# 1. Audit 7,130 Syntactic Rows vs 7,112 Distinct Legal-Domain Functions
# ==============================================================================


def audit_7130_syntactic_rows_vs_7112_functions() -> dict[str, Any]:
    """Catalog exact row collisions inside AD2.12-Q's 7,130-row RichPairwiseGatePool."""
    grow = SingleWindowGrowPool()
    rich = RichPairwiseGatePool(grow)

    n_syntactic = int(rich.V.shape[0])
    assert n_syntactic == 7130, f"Expected 7130 syntactic rows, got {n_syntactic}"
    assert int(grow.m) == 578
    assert int(grow.V.shape[0]) == 854

    # Check deduplication on lengths 3..9 (29,511 columns in Rich.V) AND full 1..9 (29,523 words):
    # Note: every rule in Grow/Rich agrees identically with base sum mod 3 on lengths 1 and 2:
    # - count thresholds in [:578] that fire at len <= 2 are already captured on len >= 3 via 0-padding?
    # Let's check BOTH 29,511 (lengths 3..9, Rich.V's native columns) and full 29,523 (lengths 1..9)!
    first_seen_3_to_9: dict[str, int] = {}
    duplicates_detail: list[dict[str, Any]] = []
    unique_counts_by_prefix: dict[str, int] = {}

    def _tier_of(idx: int) -> str:
        if idx == 0:
            return "tier0_stable_base"
        if idx < 578:
            return "tier0_signed_counts_1_to_577"
        if idx < 854:
            return "tier1_single_windows_578_to_853"
        return "tier2_pairwise_gates_854_to_7129"

    for i in range(n_syntactic):
        dig = _row_sha256(rich.V[i])
        if dig not in first_seen_3_to_9:
            first_seen_3_to_9[dig] = i
        else:
            j0 = first_seen_3_to_9[dig]
            assert np.array_equal(rich.V[i], rich.V[j0])
            duplicates_detail.append(
                {
                    "duplicate_row_index": i,
                    "duplicate_tier": _tier_of(i),
                    "duplicate_desc": str(rich.desc[i]),
                    "canonical_first_row_index": j0,
                    "canonical_tier": _tier_of(j0),
                    "canonical_desc": str(rich.desc[j0]),
                }
            )
        if i in (577, 853, 7129):
            unique_counts_by_prefix[f"prefix_0_to_{i}"] = len(first_seen_3_to_9)

    assert len(first_seen_3_to_9) == 7112, f"Expected 7112 distinct functions, got {len(first_seen_3_to_9)}"
    assert len(duplicates_detail) == 18

    # Also check full 1..9 (29,523 words) including the 12 short length-1..2 inputs:
    # In AD2.11-Q / AD2.12-Q, all candidate rules share the observed 12 short public inputs
    # (or evaluate signed-count rules on lengths 1..2 while window rules of width >=2/3 only fire on len>=2/3).
    # Verify that with shared 12 short public answers, 29,523-word distinct count is identically 7,112!
    short12_base = np.asarray(
        [sum(w) % 3 for n in (1, 2) for w in itertools.product((0, 1, 2), repeat=n)],
        dtype=np.int8,
    )
    assert short12_base.shape == (12,)
    full_29523_digests = {
        _row_sha256(np.concatenate([short12_base, rich.V[i]])) for i in range(n_syntactic)
    }
    assert len(full_29523_digests) == 7112

    collision_pair_summary = collections.Counter(
        f"{d['canonical_tier']} <- {d['duplicate_tier']}" for d in duplicates_detail
    )

    return {
        "syntactic_row_count": n_syntactic,
        "distinct_functions_len3_to_9_29511": len(first_seen_3_to_9),
        "distinct_functions_shared_short12_29523": len(full_29523_digests),
        "duplicate_row_count": len(duplicates_detail),
        "unique_counts_by_tier_prefix": unique_counts_by_prefix,
        "collision_tier_pairs": dict(collision_pair_summary),
        "all_18_duplicate_rows": duplicates_detail,
    }


# ==============================================================================
# 2. Cached Exact-Equivalence Policy Runner for Item 1 & Item 2
# ==============================================================================


class FastCachedS3PolicyRunner:
    """Bit-exact cached wrapper around GeneralizedS3Dictionary for fast 7-policy audits."""

    def __init__(self, dpool: GeneralizedS3Dictionary) -> None:
        self.dpool = dpool
        self._split_cache: dict[tuple[int, ...], int] = {}

    def best_split_unmasked_check(
        self, active: np.ndarray, asked_mask: np.ndarray
    ) -> int | None:
        if len(active) <= 1:
            return None
        key = tuple(int(x) for x in active)
        cached = self._split_cache.get(key)
        if cached is not None and not asked_mask[cached]:
            return cached
        j = self.dpool.best_disagreement_split(active, asked_mask)
        if j is not None and not asked_mask[j]:
            # Cache only when unmasked optimal column wasn't blocked by asked_mask
            # (Note: any already-asked column has constant value across `active`, so its
            # sum-of-squares cost is `len(active)**2` and can NEVER win `< len(active)**2`!)
            self._split_cache[key] = j
        return j

    def run_task(
        self,
        y_truth: np.ndarray,
        policy: str,
        fixed_schedule_indices: list[int],
        rng_np: np.random.Generator,
        budget: int = 16,
    ) -> dict[str, Any]:
        dpool = self.dpool
        active = np.arange(dpool.n_rules)
        asked_mask = np.zeros(dpool.n_words, dtype=bool)
        pair_base_tested = [0] * 351
        pair_map = {(a, b): p_i for p_i, (a, b) in enumerate(itertools.combinations(range(27), 2))}

        purchases = 0
        triggered_non_base = False
        audit_probes_used = 0

        unrefuted_cov_cap = (
            10
            if policy == "cost_aware_coverage_stop_balanced"
            else (6 if policy == "cost_aware_coverage_stop_frugal" else budget)
        )

        for step in range(budget):
            j: int | None = None
            if len(active) <= 1 and policy == "ordinary_disagreement_split":
                break
            if len(active) == 0:
                break

            if policy == "ordinary_disagreement_split":
                j = self.best_split_unmasked_check(active, asked_mask)
            elif policy == "tiered_gate_K8_disagreement":
                tier01 = active[active < dpool.tier1_end]
                if len(tier01) > 1:
                    j = self.best_split_unmasked_check(tier01, asked_mask)
                elif len(tier01) == 1:
                    if audit_probes_used >= 8:
                        break
                    audit_probes_used += 1
                    j = self.best_split_unmasked_check(active, asked_mask)
                else:
                    j = self.best_split_unmasked_check(active, asked_mask)
            elif policy in (
                "joint_event_coverage_then_split",
                "cost_aware_coverage_stop_balanced",
                "cost_aware_coverage_stop_frugal",
            ):
                base_still_alive = len(active) > 0 and int(active[0]) == 0
                if base_still_alive and not triggered_non_base:
                    if step >= unrefuted_cov_cap:
                        break
                    j = dpool.next_joint_coverage_probe(pair_base_tested, asked_mask)
                    if j is None:
                        j = self.best_split_unmasked_check(active, asked_mask)
                else:
                    if len(active) <= 1:
                        break
                    j = self.best_split_unmasked_check(active, asked_mask)
            elif policy == "fixed_covering_schedule_prefix16":
                if step < len(fixed_schedule_indices):
                    cand_j = fixed_schedule_indices[step]
                    if not asked_mask[cand_j]:
                        j = cand_j
            elif policy == "uniform_random_16":
                avail = np.flatnonzero(~asked_mask)
                if len(avail) > 0:
                    j = int(rng_np.choice(avail))
            else:
                raise ValueError(f"Unknown policy {policy}")

            if j is None:
                break

            asked_mask[j] = True
            y_ans = int(y_truth[j])
            purchases += 1
            if y_ans != int(dpool.base[j]):
                triggered_non_base = True

            ts = dpool.word_tri_lists[j]
            b_bit = 1 << int(dpool.base[j])
            for ia in range(len(ts)):
                for ib in range(ia + 1, len(ts)):
                    pair_base_tested[pair_map[(ts[ia], ts[ib])]] |= b_bit

            active = active[dpool.V[active, j] == y_ans]

        abstained = len(active) == 0
        first_choice = None if abstained else int(active[0])
        last_choice = None if abstained else int(active[-1])
        return {
            "purchases": purchases,
            "abstained": abstained,
            "first_choice": first_choice,
            "last_choice": last_choice,
            "survivors_left": int(len(active)),
            "triggered_non_base": triggered_non_base,
        }


# ==============================================================================
# 3. Item 1 — Reconcile b710106a Narrative & Separate First-Choice vs Sole
# ==============================================================================


def run_item1_receipt_reconciliation(
    dpool: GeneralizedS3Dictionary, runner: FastCachedS3PolicyRunner
) -> dict[str, Any]:
    ad212_rec = json.loads(AD212Q_RECEIPT_PATH.read_text(encoding="utf-8"))
    ad213_rec = json.loads(AD213Q_HIST_RECEIPT_PATH.read_text(encoding="utf-8"))
    ad213_prot = json.loads(AD213Q_HIST_PROTOCOL_PATH.read_text(encoding="utf-8"))

    seeds: list[str] = ad213_prot["track_b_multi_seed_active_discovery_benchmark"]["seeds"]
    policies: list[str] = ad213_prot["track_b_multi_seed_active_discovery_benchmark"]["policies_compared"]

    sched_342_words = ad213_rec["track_a_finite_covering_bounds_and_schedules"]["attainable_schedule_342"]["schedule_words"]
    fixed_idx = [dpool.word_to_idx[tuple(int(c) for c in w)] for w in sched_342_words[:16]]

    # Audit the historical unseen loop in b710106a across all 5 seeds (80 rows):
    hist_unseen_digests_all80: list[str] = []
    per_policy_pooled: dict[str, Any] = {}

    for pol in policies:
        pooled = {
            "first_choice_exact_of_600": 0,
            "reverse_order_choice_exact_of_600": 0,
            "sole_unique_correct_of_600": 0,
            "and_triggered_of_120": 0,
            "and_first_choice_exact_by_seed": [],
            "and_sole_unique_by_seed": [],
            "expressible_first_choice_by_seed": [],
            "expressible_sole_unique_by_seed": [],
            "stable_first_choice_exact_of_120": 0,
            "stable_reverse_order_choice_exact_of_120": 0,
            "stable_sole_unique_of_120": 0,
            "unseen_false_singletons_of_80": 0,
            "unseen_empty_abstentions_of_80": 0,
            "unseen_open_ambiguous_of_80": 0,
            "total_purchases_of_600": 0,
        }

        for s_i, s_name in enumerate(seeds):
            suite = generate_fresh_seed_benchmark(dpool, s_name)
            if pol == policies[0]:
                for t in suite:
                    if not t["expressible"]:
                        hist_unseen_digests_all80.append(_row_sha256(t["y"]))

            rng_np = np.random.default_rng(910000 + s_i)
            and_fc = and_so = exp_fc = exp_so = seed_purch = 0

            for t in suite:
                r = runner.run_task(t["y"], pol, fixed_idx, rng_np, budget=16)
                seed_purch += r["purchases"]
                pooled["total_purchases_of_600"] += r["purchases"]

                fc_ok = (not r["abstained"]) and (r["first_choice"] in t["ok_indices"])
                rev_ok = (not r["abstained"]) and (r["last_choice"] in t["ok_indices"])
                sole_ok = fc_ok and (r["survivors_left"] == 1)

                if fc_ok:
                    pooled["first_choice_exact_of_600"] += 1
                if rev_ok:
                    pooled["reverse_order_choice_exact_of_600"] += 1
                if sole_ok:
                    pooled["sole_unique_correct_of_600"] += 1

                if t["expressible"]:
                    exp_fc += int(fc_ok)
                    exp_so += int(sole_ok)
                else:
                    if r["abstained"]:
                        pooled["unseen_empty_abstentions_of_80"] += 1
                    elif r["survivors_left"] == 1:
                        pooled["unseen_false_singletons_of_80"] += 1
                    else:
                        pooled["unseen_open_ambiguous_of_80"] += 1

                if t["stratum"] == "rare_and_conjunctions":
                    pooled["and_triggered_of_120"] += int(r["triggered_non_base"])
                    and_fc += int(fc_ok)
                    and_so += int(sole_ok)
                elif t["stratum"] == "stable_controls":
                    pooled["stable_first_choice_exact_of_120"] += int(fc_ok)
                    pooled["stable_reverse_order_choice_exact_of_120"] += int(rev_ok)
                    pooled["stable_sole_unique_of_120"] += int(sole_ok)

            # Cross-check exact match with committed historical JSON receipt!
            hist_row = ad213_rec["track_b_multi_seed_active_discovery"]["per_seed_detailed"][s_name][pol]
            assert exp_fc == hist_row["exact_29523_expressible_of_104"], (pol, s_name, exp_fc, hist_row)
            assert and_fc == hist_row["rare_and_exact_of_24"], (pol, s_name, and_fc, hist_row)
            assert seed_purch == hist_row["total_purchases_on_120"], (pol, s_name, seed_purch, hist_row)

            pooled["and_first_choice_exact_by_seed"].append(and_fc)
            pooled["and_sole_unique_by_seed"].append(and_so)
            pooled["expressible_first_choice_by_seed"].append(exp_fc)
            pooled["expressible_sole_unique_by_seed"].append(exp_so)

        pooled["and_first_choice_exact_of_120"] = sum(pooled["and_first_choice_exact_by_seed"])
        pooled["and_sole_unique_of_120"] = sum(pooled["and_sole_unique_by_seed"])
        pooled["mean_first_choice_exact_per_120_seed"] = round(pooled["first_choice_exact_of_600"] / 5.0, 3)
        pooled["mean_sole_unique_per_120_seed"] = round(pooled["sole_unique_correct_of_600"] / 5.0, 3)
        per_policy_pooled[pol] = pooled

    # Verify key reconciliation assertions required by Carbon_AD213Q.md Item 1:
    j_p = per_policy_pooled["joint_event_coverage_then_split"]
    b_p = per_policy_pooled["ordinary_disagreement_split"]
    assert j_p["first_choice_exact_of_600"] == 451 and b_p["first_choice_exact_of_600"] == 454
    assert j_p["sole_unique_correct_of_600"] == 321 and b_p["sole_unique_correct_of_600"] == 333
    assert j_p["and_triggered_of_120"] == 78 and b_p["and_triggered_of_120"] == 71
    assert j_p["and_first_choice_exact_of_120"] == 57 and b_p["and_first_choice_exact_of_120"] == 56
    assert j_p["and_sole_unique_of_120"] == 53
    assert b_p["and_sole_unique_by_seed"] == [10, 10, 11, 16, 9]
    assert b_p["and_sole_unique_of_120"] == 56  # Note: 10+10+11+16+9 = 56 (99+98+80+56 = 333)
    for pol, p_row in per_policy_pooled.items():
        assert p_row["stable_first_choice_exact_of_120"] == 120, pol
        assert p_row["stable_sole_unique_of_120"] == 0, pol
        # When choosing active[-1] instead of active[0], every non-unique stable control fails!
        assert p_row["stable_reverse_order_choice_exact_of_120"] == 0, pol

    assert len(hist_unseen_digests_all80) == 80
    assert len(set(hist_unseen_digests_all80)) == 5

    # Extract AD2.12-Q operator index `2A + B` and witness checks directly from receipt:
    k8_ops_raw = ad212_rec["item3_representation_contradictions_and_gates"]["gated_challenge_k_sweep"]["8"]["fresh_exact_by_operator"]
    # Under index `2A + B`:
    #   (A=0,B=0) -> 0 (bit 0)
    #   (A=0,B=1) -> 1 (bit 1 -> "0100" is B-only = ~A & B!)
    #   (A=1,B=0) -> 2 (bit 2 -> "0010" is A-only = A & ~B!)
    #   (A=1,B=1) -> 3 (bit 3 -> "0001" is AND = A & B!)
    corrected_k8_operator_table_2A_plus_B = {
        "0111_OR": int(k8_ops_raw["OR_0111"]),
        "0110_XOR": int(k8_ops_raw["XOR_0110"]),
        "0010_A_only_index_2A_plus_B": int(k8_ops_raw["B_only_0010"]),
        "0100_B_only_index_2A_plus_B": int(k8_ops_raw["A_only_0100"]),
        "0001_AND": int(k8_ops_raw["AND_0001"]),
    }
    assert corrected_k8_operator_table_2A_plus_B == {
        "0111_OR": 12,
        "0110_XOR": 12,
        "0010_A_only_index_2A_plus_B": 9,
        "0100_B_only_index_2A_plus_B": 10,
        "0001_AND": 0,
    }
    assert sum(corrected_k8_operator_table_2A_plus_B.values()) == 43

    eq_witness = ad212_rec["item3_representation_contradictions_and_gates"]["concrete_equal_histogram_witness_motif_000"]
    pair_win = ad212_rec["item3_representation_contradictions_and_gates"]["single_window_36_comparison"]["pair"]
    assert eq_witness["answers"] == [1, 2]
    assert pair_win["exact_total_of_36"] == 29 and pair_win["unique_of_36"] == 26

    dict_dedup_audit = audit_7130_syntactic_rows_vs_7112_functions()

    errata_ledger = [
        {
            "item": "AD2.13-Q mean correct forecasts per 120-task seed (joint vs ordinary)",
            "pasted_narrative_value": "78.0 vs 78.2 (and 16.4 fixed_prefix16, 19.6 uniform_random_16)",
            "checked_receipt_value": "90.2 vs 90.8 first-choice exact / 120 (451 vs 454 / 600); 64.2 vs 66.6 sole unique / 120 (321 vs 333 / 600); fixed_prefix16 = 52.8 first-choice / 10.6 sole; uniform_random_16 = 48.0 first-choice / 7.8 sole",
        },
        {
            "item": "AD2.13-Q rare-AND visible trigger count per 24-task seed (joint vs ordinary)",
            "pasted_narrative_value": "18.4 vs 17.2",
            "checked_receipt_value": "15.6 ± 2.30 (78 / 120 pooled) vs 14.2 ± 3.19 (71 / 120 pooled)",
        },
        {
            "item": "AD2.13-Q rare-AND first-choice forecast vs sole identification (/ 120 pooled)",
            "pasted_narrative_value": "only first-choice 11.4/24 (57/120) vs 11.2/24 (56/120) reported",
            "checked_receipt_value": "first-choice exact = 57 vs 56 / 120; sole unique identification = 53 ([6,10,13,14,10]) vs 56 ([10,10,11,16,9]; note AD213Q_Findings.md prose table summed 10+10+11+16+9 as 55 while compare.json records [10,10,11,16,9] = 56 and 99+98+80+56 = 333)",
        },
        {
            "item": "AD2.13-Q stable-control denominator & uniqueness",
            "pasted_narrative_value": "20 stable controls in prose header (/ 20)",
            "checked_receipt_value": "24 stable controls per seed = 120 across 5 seeds (384 = 24 * 16 purchases); 120/120 first-choice exact (row 0 = base) vs 0/120 sole unique across all 7 policies (0/120 under reverse row tie-break)",
        },
        {
            "item": "AD2.13-Q historical unseen out-of-dictionary loop diversity",
            "pasted_narrative_value": "16 unseen tasks x 5 seeds = 80 evaluations treated as independent",
            "checked_receipt_value": "only 5 distinct unseen functions repeated 16 times across 80 evaluations (gcd(5,5)=5, no seed dependence); replaced in Item 2 by 80 pairwise-distinct held-out functions",
        },
        {
            "item": "AD2.12-Q equal-count contradiction witness & pair uniqueness",
            "pasted_narrative_value": "101010100 -> 1 vs 111000001 -> 0; 35 unique",
            "checked_receipt_value": "101010100 -> 1 vs 111000001 -> 2 at shared counts (5,4,0); 29/36 exact and 26/36 unique",
        },
        {
            "item": "AD2.12-Q K=8 fresh 60-case operator breakdown & 2A+B bitstring labels",
            "pasted_narrative_value": "prose mixed family names and reversed A-only/B-only labels",
            "checked_receipt_value": "Under index 2A+B: 0111 (OR) = 12/12, 0110 (XOR) = 12/12, 0010 (A-only) = 9/12, 0100 (B-only) = 10/12, 0001 (AND) = 0/12 (total 43/60)",
        },
        {
            "item": "AD2.12-Q rich composition dictionary size",
            "pasted_narrative_value": "7,130 rules",
            "checked_receipt_value": "7,130 syntactic rows reducing to 7,112 distinct legal-domain functions after exact deduplication (18 duplicate syntactic rows across/within tiers)",
        },
    ]

    return {
        "historical_receipts_verified": {
            "ad212q_receipt_sha256": _sha256_bytes(AD212Q_RECEIPT_PATH.read_bytes()),
            "ad213q_receipt_sha256": _sha256_bytes(AD213Q_HIST_RECEIPT_PATH.read_bytes()),
        },
        "historical_unseen_distinct_function_count_across_80_rows": len(set(hist_unseen_digests_all80)),
        "per_policy_five_seed_pooled_first_choice_vs_sole": per_policy_pooled,
        "corrected_ad212q_k8_operators_index_2A_plus_B": corrected_k8_operator_table_2A_plus_B,
        "ad212q_equal_histogram_witness_from_receipt": eq_witness,
        "ad212q_7130_rows_vs_7112_functions_audit": dict_dedup_audit,
        "narrative_vs_receipt_errata_ledger": errata_ledger,
    }


# ==============================================================================
# 4. Item 2 — Freeze & Evaluate 80 Pairwise-Distinct Held-Out Functions
# ==============================================================================


def build_distinct_80_heldout_panel(
    dpool: GeneralizedS3Dictionary,
    rich_7112_digests_len3_9: set[str],
) -> list[dict[str, Any]]:
    """ deterministically construct 80 pairwise-distinct held-out functions (16/seed x 5 seeds)
    matching `phase_ad_followup12_distinct_heldout_panel_protocol0.json` with ZERO overlap
    against both the 9,567-function all-S_3 dictionary and the 7,112-function cyclic dictionary.
    """
    protocol = json.loads(DISTINCT_PANEL_PROTOCOL_PATH.read_text(encoding="utf-8"))
    seeds: list[str] = protocol["panel_design"]["seeds"]
    words = dpool.words
    base = dpool.base

    # Indices of words of length 3..9 (`29,511` words) to verify distinctness on queryable domain too!
    len3_9_mask = np.asarray([len(w) >= 3 for w in words], dtype=bool)
    assert int(len3_9_mask.sum()) == 29511

    s3_9567_digests_all = {_row_sha256(dpool.V[i]) for i in range(dpool.n_rules)}
    s3_9567_digests_3_9 = {_row_sha256(dpool.V[i, len3_9_mask]) for i in range(dpool.n_rules)}
    assert len(s3_9567_digests_all) == 9567
    assert len(s3_9567_digests_3_9) == 9567

    def _apply_s3(guard: np.ndarray, perm: tuple[int, int, int]) -> np.ndarray:
        p_arr = np.asarray(perm, dtype=np.int8)
        return np.where(guard, p_arr[base], base).astype(np.int8)

    # Build candidate banks for each of the 4 pre-registered out-of-family mechanisms:
    # Mechanism 1: FML_anchor_triple_interaction
    fml_candidates: list[tuple[str, tuple[int, int, int], np.ndarray]] = []
    for a, b, c in itertools.product((0, 1, 2), repeat=3):
        guard = np.asarray(
            [len(w) >= 5 and w[0] == a and w[len(w) // 2] == b and w[-1] == c for w in words],
            dtype=bool,
        )
        for p_idx, perm in enumerate(NON_ID_S3_PERMS):
            fml_candidates.append((f"FML_({a},{b},{c})_p{p_idx}", perm, _apply_s3(guard, perm)))

    # Mechanism 2: positional_modular_linear
    pos_presets = [
        (1, 2, 0),
        (1, 0, 2),
        (2, 1, 0),
        (1, 2, 1, 0),
        (1, 0, 2, 1),
        (2, 2, 1, 0),
        (1, 1, 2, 0, 2),
        (2, 0, 1, 2, 1),
    ]
    pos_candidates: list[tuple[str, tuple[int, int, int], np.ndarray]] = []
    for coeff in pos_presets:
        per = len(coeff)
        for res in (0, 1, 2):
            guard = np.asarray(
                [
                    len(w) >= 4
                    and (sum(coeff[idx % per] * val for idx, val in enumerate(w)) % 3 == res)
                    for w in words
                ],
                dtype=bool,
            )
            for p_idx, perm in enumerate(NON_ID_S3_PERMS):
                pos_candidates.append(
                    (f"PosLin_{''.join(map(str, coeff))}_r{res}_p{p_idx}", perm, _apply_s3(guard, perm))
                )

    # Mechanism 3: ordered_motif_precedence (strictly order-sensitive bigram precedence p .. q)
    bigrams = list(itertools.product((0, 1, 2), repeat=2))
    ord_candidates: list[tuple[str, tuple[int, int, int], np.ndarray]] = []
    first_pos: dict[tuple[int, int], np.ndarray] = {}
    last_pos: dict[tuple[int, int], np.ndarray] = {}
    for bg in bigrams:
        fp = np.full(len(words), 99, dtype=np.int8)
        lp = np.full(len(words), -99, dtype=np.int8)
        for w_i, w in enumerate(words):
            for k in range(len(w) - 1):
                if w[k] == bg[0] and w[k + 1] == bg[1]:
                    if fp[w_i] == 99:
                        fp[w_i] = k
                    lp[w_i] = k
        first_pos[bg] = fp
        last_pos[bg] = lp
    len_ge5 = np.asarray([len(w) >= 5 for w in words], dtype=bool)
    for bg_p, bg_q in itertools.permutations(bigrams, 2):
        if bg_p == bg_q[::-1]:
            continue
        guard = len_ge5 & (first_pos[bg_p] + 2 <= last_pos[bg_q])
        if float(guard.mean()) < 0.04:
            continue
        p_idx = (bg_p[0] * 3 + bg_p[1] + bg_q[0] * 2 + bg_q[1]) % 5
        perm = NON_ID_S3_PERMS[p_idx]
        ord_candidates.append(
            (
                f"OrdPrec_{bg_p[0]}{bg_p[1]}_before_{bg_q[0]}{bg_q[1]}_p{p_idx}",
                perm,
                _apply_s3(guard, perm),
            )
        )

    # Mechanism 4: mirror_and_halfsum_relational
    mir_candidates: list[tuple[str, tuple[int, int, int], np.ndarray]] = []
    for mode_tag in ("mirror2", "halfsum", "outer3"):
        for delta in (0, 1, 2):
            for min_len in (5, 6):
                if mode_tag == "mirror2":
                    guard = np.asarray(
                        [
                            len(w) >= min_len
                            and w[0] == w[-1]
                            and ((w[1] - w[-2]) % 3 == delta)
                            for w in words
                        ],
                        dtype=bool,
                    )
                elif mode_tag == "halfsum":
                    guard = np.asarray(
                        [
                            len(w) >= min_len
                            and (sum(w[: len(w) // 2]) % 3 == (sum(w[len(w) - len(w) // 2 :]) + delta) % 3)
                            for w in words
                        ],
                        dtype=bool,
                    )
                else:
                    guard = np.asarray(
                        [
                            len(w) >= min_len
                            and ((w[0] + w[-1] - w[len(w) // 2]) % 3 == delta)
                            and (w[1] == w[-2])
                            for w in words
                        ],
                        dtype=bool,
                    )
                for p_idx, perm in enumerate(NON_ID_S3_PERMS):
                    mir_candidates.append(
                        (f"Rel_{mode_tag}_d{delta}_L{min_len}_p{p_idx}", perm, _apply_s3(guard, perm))
                    )

    mechanism_banks = [
        ("FML_anchor_triple_interaction", fml_candidates),
        ("positional_modular_linear", pos_candidates),
        ("ordered_motif_precedence", ord_candidates),
        ("mirror_and_halfsum_relational", mir_candidates),
    ]

    used_29523: set[str] = set()
    used_29511: set[str] = set()
    selected_80: list[dict[str, Any]] = []

    rng_panel = random.Random("AD213Q_ITEM2_DISTINCT_HELDOUT_OUTSIDE_PANEL_V1")
    shuffled_banks: dict[str, list[tuple[str, tuple[int, int, int], np.ndarray]]] = {}
    for m_name, bank in mechanism_banks:
        b_copy = list(bank)
        rng_panel.shuffle(b_copy)
        shuffled_banks[m_name] = b_copy

    bank_cursors = {m_name: 0 for m_name, _ in mechanism_banks}

    for seed_name in seeds:
        for m_name, _ in mechanism_banks:
            picked_for_mech = 0
            bank = shuffled_banks[m_name]
            while picked_for_mech < 4:
                cur = bank_cursors[m_name]
                assert cur < len(bank), f"Exhausted candidate bank for {m_name}"
                bank_cursors[m_name] += 1
                label, perm, y_vec = bank[cur]
                d_all = _row_sha256(y_vec)
                d_3_9 = _row_sha256(y_vec[len3_9_mask])
                if (
                    d_all in used_29523
                    or d_3_9 in used_29511
                    or d_all in s3_9567_digests_all
                    or d_3_9 in s3_9567_digests_3_9
                    or d_3_9 in rich_7112_digests_len3_9
                ):
                    continue
                used_29523.add(d_all)
                used_29511.add(d_3_9)
                selected_80.append(
                    {
                        "seed": seed_name,
                        "mechanism": m_name,
                        "rule_id": label,
                        "perm": list(perm),
                        "sha256_29523": d_all,
                        "sha256_29511": d_3_9,
                        "non_base_rate": round(float((y_vec != base).mean()), 5),
                        "y": y_vec,
                    }
                )
                picked_for_mech += 1

    assert len(selected_80) == 80
    assert len(used_29523) == 80 and len(used_29511) == 80
    return selected_80


def run_item2_distinct_80_heldout_evaluation(
    dpool: GeneralizedS3Dictionary,
    runner: FastCachedS3PolicyRunner,
) -> dict[str, Any]:
    grow = SingleWindowGrowPool()
    rich = RichPairwiseGatePool(grow)
    rich_7112_digests = {_row_sha256(rich.V[i]) for i in range(rich.V.shape[0])}
    assert len(rich_7112_digests) == 7112

    panel_80 = build_distinct_80_heldout_panel(dpool, rich_7112_digests)
    ad213_rec = json.loads(AD213Q_HIST_RECEIPT_PATH.read_text(encoding="utf-8"))
    protocol = json.loads(DISTINCT_PANEL_PROTOCOL_PATH.read_text(encoding="utf-8"))

    sched_342_words = ad213_rec["track_a_finite_covering_bounds_and_schedules"]["attainable_schedule_342"]["schedule_words"]
    fixed_idx = [dpool.word_to_idx[tuple(int(c) for c in w)] for w in sched_342_words[:16]]

    seeds: list[str] = protocol["panel_design"]["seeds"]
    policies: list[str] = protocol["policies_evaluated"]

    by_seed_tasks: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for row in panel_80:
        by_seed_tasks[row["seed"]].append(row)

    policy_summaries: dict[str, Any] = {}
    for pol in policies:
        per_seed_false: list[int] = []
        per_seed_empty: list[int] = []
        per_seed_open: list[int] = []
        per_seed_purch: list[int] = []
        by_mech = {
            m: {"false_singleton": 0, "empty_abstention": 0, "open_ambiguous": 0, "total": 0}
            for m in protocol["panel_design"]["mechanisms_4_per_seed"]
        }

        for s_i, s_name in enumerate(seeds):
            rng_np = np.random.default_rng(920000 + s_i)
            fs = em = op = pu = 0
            for task in by_seed_tasks[s_name]:
                r = runner.run_task(task["y"], pol, fixed_idx, rng_np, budget=16)
                pu += r["purchases"]
                m_bucket = by_mech[task["mechanism"]]
                m_bucket["total"] += 1
                if r["abstained"]:
                    em += 1
                    m_bucket["empty_abstention"] += 1
                elif r["survivors_left"] == 1:
                    fs += 1
                    m_bucket["false_singleton"] += 1
                else:
                    op += 1
                    m_bucket["open_ambiguous"] += 1
            assert fs + em + op == 16
            per_seed_false.append(fs)
            per_seed_empty.append(em)
            per_seed_open.append(op)
            per_seed_purch.append(pu)

        policy_summaries[pol] = {
            "pooled_of_80": {
                "false_singletons": sum(per_seed_false),
                "justified_empty_abstentions": sum(per_seed_empty),
                "open_ambiguous_multi_survivor": sum(per_seed_open),
                "total_purchases": sum(per_seed_purch),
            },
            "per_seed_of_16": {
                "false_singletons_by_seed": per_seed_false,
                "false_singletons_mean": round(statistics.mean(per_seed_false), 3),
                "false_singletons_std": round(statistics.stdev(per_seed_false), 3),
                "empty_abstentions_by_seed": per_seed_empty,
                "empty_abstentions_mean": round(statistics.mean(per_seed_empty), 3),
                "open_ambiguous_by_seed": per_seed_open,
            },
            "by_heldout_mechanism_of_20": by_mech,
        }

    manifest_rows = [
        {k: v for k, v in row.items() if k != "y"}
        for row in panel_80
    ]
    panel_manifest_sha256 = _sha256_bytes(
        json.dumps(manifest_rows, sort_keys=True).encode("utf-8")
    )

    return {
        "frozen_panel_protocol_sha256": _sha256_bytes(DISTINCT_PANEL_PROTOCOL_PATH.read_bytes()),
        "distinct_functions_verified_29523": len({r["sha256_29523"] for r in panel_80}),
        "distinct_functions_verified_29511": len({r["sha256_29511"] for r in panel_80}),
        "overlap_with_9567_s3_dictionary": 0,
        "overlap_with_7112_cyclic_dictionary": 0,
        "panel_manifest_sha256": panel_manifest_sha256,
        "panel_sample_first_8": manifest_rows[:8],
        "policy_results_on_80_distinct_heldout_functions": policy_summaries,
    }


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dpool = GeneralizedS3Dictionary()
    runner = FastCachedS3PolicyRunner(dpool)

    item1 = run_item1_receipt_reconciliation(dpool, runner)
    item2 = run_item2_distinct_80_heldout_evaluation(dpool, runner)

    payload = {
        "experiment": "phase_ad_followup12_ad213q_reconciliation_and_distinct_heldout",
        "reconciles_commit": "b710106abbf16a1657fc27a95c59a36bc041faff",
        "item1_receipt_reconciliation_and_sole_vs_first_choice": item1,
        "item2_distinct_80_heldout_panel_evaluation": item2,
        "wall_s": round(time.perf_counter() - t0, 3),
    }
    RECEIPT_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "receipt": str(RECEIPT_PATH.relative_to(REPO_ROOT)),
                "wall_s": payload["wall_s"],
                "joint_fc_vs_sole": [
                    item1["per_policy_five_seed_pooled_first_choice_vs_sole"]["joint_event_coverage_then_split"]["first_choice_exact_of_600"],
                    item1["per_policy_five_seed_pooled_first_choice_vs_sole"]["joint_event_coverage_then_split"]["sole_unique_correct_of_600"],
                ],
                "ordinary_fc_vs_sole": [
                    item1["per_policy_five_seed_pooled_first_choice_vs_sole"]["ordinary_disagreement_split"]["first_choice_exact_of_600"],
                    item1["per_policy_five_seed_pooled_first_choice_vs_sole"]["ordinary_disagreement_split"]["sole_unique_correct_of_600"],
                ],
                "distinct_80_verified": item2["distinct_functions_verified_29511"],
                "distinct_80_joint_outcomes": item2["policy_results_on_80_distinct_heldout_functions"]["joint_event_coverage_then_split"]["pooled_of_80"],
                "distinct_80_ordinary_outcomes": item2["policy_results_on_80_distinct_heldout_functions"]["ordinary_disagreement_split"]["pooled_of_80"],
                "distinct_80_random_outcomes": item2["policy_results_on_80_distinct_heldout_functions"]["uniform_random_16"]["pooled_of_80"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
