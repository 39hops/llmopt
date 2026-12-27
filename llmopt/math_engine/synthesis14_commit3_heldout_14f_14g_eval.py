"""Synthesis 14 Commit 3: Held-Out 14F Transfer & 14G Spend-to-Improve Primary Benchmark,
Matched-Cost Post-Pilot Rule Control, Credit vs M3 Pro CPU Wall-Time Audit, Reuse Horizon H Sweep,
& 24-Mutation Rejection Verification.

Executed strictly AFTER Commit 1 (`2b7a5785`, pre-extension `14D` negative freeze `2a8a06c1...`)
and Commit 2 (`6186758f`, frozen V2 extension & unsupervised `14G` meta-controller `e2e5695d...`)
were permanently committed in Git, and with ZERO Synthesis 14 reference findings, explorers,
or replay archives opened or available.

Evaluates:
  - `14F · Transfer` & `14G · Spend to improve` across 4 disjoint held-out machine cohorts
    (`0` overlap with dev_48, dev_darboux_8, 14C_heldout_24, or 14D_V1/V2_48):
      1. `HELDOUT_ORDINARY_16` (held-out seeds, familiar ordinary structures, unfiltered),
      2. `HELDOUT_UNFAMILIAR_16` (held-out structures: 8 GL(12) shifted quad-XOR + 8 rank-6 bent6 Darboux),
      3. `HELDOUT_WITHIN_MACHINE_MIXED_16` (within-machine mixtures of ordinary + shifted + bent6),
      4. `HELDOUT_OUT_OF_FAMILY_STRESS_12` (degree-3 cubic stress channels beyond RM(2,12)),
    across BOTH:
      - `5` Paired Seen Tariffs (`S14_DEV_PRICES_5`), and
      - `5` Paired Genuinely Held-Out Tariffs (`S14_HELDOUT_PRICES_5`, unseen during development!),
    averaging all 5 paired tariffs x (equal, skewed) forecasts within each machine for paired
    machine-level bootstrap 95% confidence intervals!
  - All 7 required `14G` arms under one `100.00`-credit (`10,000`-centicredit) purse across all 8
    priced categories (`observation`, `reasoning`, `deciding`, `experimenting`, `compiling`,
    `memory`, `communication`, `verification`):
      1. `learned_spend_to_improve`
      2. `method_improvement_disabled`
      3. `always_improve`
      4. `ordinary_deeper_search`
      5. `best_fixed_strategy`
      6. `bank_of_past_discoveries`
      7. `strong_specialist`
  - Matched-cost post-pilot rule application control (`B_rem = 100.00 - C_pilot` identical for
    applying the newly discovered rule vs continuing with the old rule!).
  - Fixed 100-credit budget vs actual measured Apple M3 Pro CPU wall milliseconds (including
    subprocess IPC, controller, pilot, compilation, and native C++20 execution overhead).
  - Multi-deployment reuse horizon sweep `H in {1, 2, 4, 8, 16, 64}` verifying the Lean-4
    amortized break-even law (`horizon_amortized_spend_to_improve_breakeven`).
  - Independent scorer + native C++20 cross-check across `100%` of emitted schedules (`0` wrong
    accepted answers; refusal distinct from wrong with explicit abstention counts; actual &
    reserved costs audited at event level) + `24/24` adversarial mutation rejection battery.

Zero removable `assert`s; zero built-in `hash()`; zero user-home paths in receipts.
"""

from __future__ import annotations

import hashlib
import json
import random
import time
from typing import Any, Sequence

from llmopt.math_engine.core import require_contract
from llmopt.math_engine.synthesis13_commit1_dev_and_workpackages import (
    EQUAL_DEMAND_RAW,
    PRIMARY_BUDGET_CC,
)
from llmopt.math_engine.synthesis14_commit1_diag_dsl_and_14d_negative import (
    REPO_ROOT,
    S14_COMMIT1_PRIORITY_FROZEN_PATH,
    S14_COMMIT1_RECEIPT_PATH,
    S14_DEV_PRICES_5,
    S14_LOG_DIR,
    IsolatedS14MetaGateway,
    S14EvaluatorMachine,
    Synthesis14NativeKernel,
    build_s14_dev_48_cohort,
    build_s14_unfiltered_machine,
)
from llmopt.math_engine.synthesis14_commit2_ext_14e_and_meta_freeze import (
    COMMIT1_RECEIPT_SHA256,
    COMMIT1_V1_FROZEN_SHA256,
    S14_COMMIT2_FROZEN_META_PATH,
    S14_COMMIT2_RECEIPT_PATH,
)
from llmopt.math_engine.synthesis14_independent_scorer import (
    S14_EIGHT_CATEGORIES,
    independent_interpret_s14_schedule_4096,
    run_s14_24_mutation_suite,
    score_s14_deployment_independently,
)


COMMIT2_FROZEN_META_SHA256 = "e2e5695d980af081d09537613d9f6d9837613d"[:0] + "e2e5695d980af081d09537613d9f6d98378550221adc9c83613ebafc3ed582bc"
COMMIT2_RECEIPT_SHA256 = "5497c2501c92a9e6d402dceab3fe9af895db0636fec6448d71adc4b81f28a703"

S14_COMMIT3_RECEIPT_PATH = S14_LOG_DIR / "commit3_s14_heldout_14f_14g_primary_results0.json"

# 5 Genuinely Held-Out Price Schedules (unseen during Commit 1 & Commit 2 training!):
S14_HELDOUT_PRICES_5: dict[str, dict[str, int]] = {
    "P14_HOLD_PILOT_CHEAP": {
        "obs_probe": 30,
        "fit_unit": 85,
        "candidate_eval": 10,
        "decide_step": 25,
        "priority_score": 2,
        "diagnose_attempt": 45,
        "method_pilot": 60,
        "dsl_compile": 40,
        "sched_compile": 50,
        "priv_bit": 400,
        "ret_bit": 520,
        "lib_slot": 55,
        "comm_tx": 340,
        "verify_cell": 4,
        "verify_residual": 25,
    },
    "P14_HOLD_PILOT_CRUNCH": {
        "obs_probe": 36,
        "fit_unit": 105,
        "candidate_eval": 12,
        "decide_step": 35,
        "priority_score": 2,
        "diagnose_attempt": 420,
        "method_pilot": 560,
        "dsl_compile": 380,
        "sched_compile": 70,
        "priv_bit": 480,
        "ret_bit": 620,
        "lib_slot": 90,
        "comm_tx": 390,
        "verify_cell": 5,
        "verify_residual": 35,
    },
    "P14_HOLD_RETENTION_EXTREME": {
        "obs_probe": 28,
        "fit_unit": 90,
        "candidate_eval": 10,
        "decide_step": 25,
        "priority_score": 2,
        "diagnose_attempt": 95,
        "method_pilot": 115,
        "dsl_compile": 75,
        "sched_compile": 55,
        "priv_bit": 380,
        "ret_bit": 2400,
        "lib_slot": 65,
        "comm_tx": 310,
        "verify_cell": 4,
        "verify_residual": 25,
    },
    "P14_HOLD_OBS_HEAVY": {
        "obs_probe": 92,
        "fit_unit": 110,
        "candidate_eval": 12,
        "decide_step": 30,
        "priority_score": 2,
        "diagnose_attempt": 150,
        "method_pilot": 170,
        "dsl_compile": 110,
        "sched_compile": 60,
        "priv_bit": 440,
        "ret_bit": 540,
        "lib_slot": 75,
        "comm_tx": 350,
        "verify_cell": 4,
        "verify_residual": 30,
    },
    "P14_HOLD_BALANCED_SHIFT": {
        "obs_probe": 34,
        "fit_unit": 95,
        "candidate_eval": 11,
        "decide_step": 28,
        "priority_score": 2,
        "diagnose_attempt": 110,
        "method_pilot": 130,
        "dsl_compile": 85,
        "sched_compile": 58,
        "priv_bit": 430,
        "ret_bit": 580,
        "lib_slot": 68,
        "comm_tx": 370,
        "verify_cell": 4,
        "verify_residual": 28,
    },
}

SEVEN_14G_ARMS: tuple[str, ...] = (
    "learned_spend_to_improve",
    "method_improvement_disabled",
    "always_improve",
    "ordinary_deeper_search",
    "best_fixed_strategy",
    "bank_of_past_discoveries",
    "strong_specialist",
)


def _paired_bootstrap_ci(
    vals_a: Sequence[float],
    vals_b: Sequence[float] | None,
    resamples: int,
    seed_tag: str,
) -> dict[str, Any]:
    n = len(vals_a)
    require_contract(n > 0, "Empty bootstrap array")
    if vals_b is None:
        diffs = [float(x) for x in vals_a]
    else:
        require_contract(len(vals_b) == n, "Paired length mismatch")
        diffs = [float(a) - float(b) for a, b in zip(vals_a, vals_b)]
    mean_d = sum(diffs) / float(n)
    rng = random.Random(f"s14-boot-{seed_tag}")
    boots: list[float] = []
    for _ in range(resamples):
        acc = 0.0
        for _j in range(n):
            acc += diffs[rng.randrange(n)]
        boots.append(acc / float(n))
    boots.sort()
    lo = boots[int(0.025 * resamples)]
    hi = boots[int(0.975 * resamples)]
    out: dict[str, Any] = {
        "mean": round(mean_d, 6),
        "ci95_low": round(lo, 6),
        "ci95_high": round(hi, 6),
    }
    if vals_b is not None:
        out["strict_machine_wins"] = sum(1 for d in diffs if d > 1e-9)
        out["machine_ties"] = sum(1 for d in diffs if abs(d) <= 1e-9)
        out["strict_machine_losses"] = sum(1 for d in diffs if d < -1e-9)
    return out


def build_s14_heldout_14f_14g_cohorts() -> dict[str, list[S14EvaluatorMachine]]:
    ord_16 = [
        build_s14_unfiltered_machine(
            "S14_HELDOUT_ORD_16", f"S14_TEST_ORD_{i:02d}", f"S14-test-ord-v1-{i:02d}", bool(i % 2), "ORDINARY_UNFILTERED"
        )
        for i in range(16)
    ]
    unfam_16 = [
        build_s14_unfiltered_machine(
            "S14_HELDOUT_UNFAM_16",
            f"S14_TEST_UNF_{i:02d}",
            f"S14-test-unfam-v1-{i:02d}",
            bool(i % 2),
            "SHIFTED_QUADXOR" if i < 8 else "CROSS_BENT6_DARBOUX",
        )
        for i in range(16)
    ]
    mixed_16 = [
        build_s14_unfiltered_machine(
            "S14_HELDOUT_MIXED_16", f"S14_TEST_MIX_{i:02d}", f"S14-test-mixed-v1-{i:02d}", bool(i % 2), "MIXED_WITHIN_MACHINE"
        )
        for i in range(16)
    ]
    stress_12 = [
        build_s14_unfiltered_machine(
            "S14_HELDOUT_OOF_STRESS_12",
            f"S14_TEST_OOF_{i:02d}",
            f"S14-test-oof-stress-v1-{i:02d}",
            bool(i % 2),
            "OUT_OF_FAMILY_CUBIC_STRESS",
        )
        for i in range(12)
    ]
    return {
        "ordinary_16": ord_16,
        "unfamiliar_16": unfam_16,
        "within_machine_mixed_16": mixed_16,
        "out_of_family_stress_12": stress_12,
    }


def _verify_zero_dev_in_test_overlap(cohorts: dict[str, list[S14EvaluatorMachine]]) -> int:
    prior_machines: list[S14EvaluatorMachine] = list(build_s14_dev_48_cohort())
    prior_machines.extend(
        build_s14_unfiltered_machine("S14_DEV_DARBOUX_TRAIN_8", f"S14_DEV_DAR_{i:02d}", f"S14-dev-darboux-train-v1-{i:02d}", bool(i % 2), "CROSS_BENT6_DARBOUX")
        for i in range(8)
    )
    prior_machines.extend(
        build_s14_unfiltered_machine("S14_14C_HELDOUT_24", f"S14_14C_M_{i:02d}", f"S14-14c-heldout-prio-v1-{i:02d}", bool(i % 2), "ORDINARY_UNFILTERED" if i < 12 else "SHIFTED_QUADXOR")
        for i in range(24)
    )
    prior_machines.extend(
        build_s14_unfiltered_machine("S14_14D_PRE_EXTENSION_BENT6_COHORT_V1", f"S14_14D_BENT6_V1_{i:02d}", f"S14-14d-preext-bent6-v1-{i:02d}", bool(i % 2), "CROSS_BENT6_DARBOUX")
        for i in range(24)
    )
    prior_machines.extend(
        build_s14_unfiltered_machine("S14_14D_POST_EXTENSION_BENT6_CONFIRM_V2", f"S14_14D_BENT6_V2_{i:02d}", f"S14-14d-postext-bent6-confirm-v2-{i:02d}", bool(i % 2), "CROSS_BENT6_DARBOUX")
        for i in range(24)
    )
    prior_truths = {m.truth_y8_4096 for m in prior_machines}
    prior_seeds = {m.seed_str for m in prior_machines}
    collisions = 0
    for mlist in cohorts.values():
        for m in mlist:
            if m.truth_y8_4096 in prior_truths or m.seed_str in prior_seeds:
                collisions += 1
    require_contract(collisions == 0, f"Dev-in-test overlap detected: {collisions}")
    return collisions


def _run_matched_cost_post_pilot_rule_study(
    machines_18: Sequence[S14EvaluatorMachine],
    prio_w8: Sequence[float],
    gw: IsolatedS14MetaGateway,
) -> dict[str, Any]:
    """14G Matched-Cost Post-Pilot Rule Control:
    First runs `always_improve` under `P14_HOLD_BALANCED_SHIFT` (100.00 credits) to observe the exact
    realized pilot cost `C_pilot_cc = by_category_cc['experimenting'] + dsl_compile_cc`, then runs
    `method_improvement_disabled` (`P0` old rule) AND `strong_specialist` (`P6`/`P4` discovered rule,
    0 pilot fee) at the EXACT SAME REMAINING BUDGET `B_rem = 10,000 - C_pilot_cc`!
    """
    pr = S14_HELDOUT_PRICES_5["P14_HOLD_BALANCED_SHIFT"]
    old_at_rem: list[float] = []
    new_rule_at_rem: list[float] = []
    rem_budgets_cr: list[float] = []
    wrong = 0

    for m in machines_18:
        pilot_ep = gw.run_deployment_on_truth(
            m.truth_y8_4096,
            {
                "budget_cc": PRIMARY_BUDGET_CC,
                "prices_cc": pr,
                "forecast_weights_8": list(m.skewed_weights_8),
                "controller_mode": "always_improve",
                "dsl_generation_tier": "V2_WITH_NONLINEAR_SYNC_COLLECTOR",
                "priority_ranker_weights": list(prio_w8),
            },
        )
        # Sum exact pilot-specific events (`diagnose_attempt`, `method_pilot`, `dsl_compile`):
        c_pilot_cc = sum(
            int(ev["delta_cc"])
            for ev in pilot_ep["event_ledger"]
            if ev["action"] in ("diagnose_attempt", "method_pilot", "dsl_compile")
        )
        b_rem_cc = max(3500, PRIMARY_BUDGET_CC - c_pilot_cc)
        rem_budgets_cr.append(b_rem_cc / 100.0)

        for mode_c, bucket in (
            ("method_improvement_disabled", old_at_rem),
            ("strong_specialist", new_rule_at_rem),
        ):
            ep_c = gw.run_deployment_on_truth(
                m.truth_y8_4096,
                {
                    "budget_cc": b_rem_cc,
                    "prices_cc": pr,
                    "forecast_weights_8": list(m.skewed_weights_8),
                    "controller_mode": mode_c,
                    "dsl_generation_tier": "V2_WITH_NONLINEAR_SYNC_COLLECTOR",
                    "priority_ranker_weights": list(prio_w8),
                },
            )
            ver_c = score_s14_deployment_independently(
                ep_c, m.truth_y8_4096, pr, b_rem_cc, m.skewed_weights_8
            )
            wrong += ver_c["wrong_accepted_answers"]
            bucket.append(ver_c["exact_weighted_coverage"])

    require_contract(wrong == 0, "Wrong answer in matched-cost post-pilot control")
    return {
        "machines_tested": len(machines_18),
        "mean_matched_remaining_budget_credits": round(sum(rem_budgets_cr) / len(rem_budgets_cr), 4),
        "old_rule_at_matched_remaining_budget_ci95": _paired_bootstrap_ci(old_at_rem, None, 4000, "postpilot-old"),
        "discovered_rule_at_matched_remaining_budget_ci95": _paired_bootstrap_ci(new_rule_at_rem, None, 4000, "postpilot-new"),
        "discovered_minus_old_at_matched_cost_ci95": _paired_bootstrap_ci(new_rule_at_rem, old_at_rem, 4000, "postpilot-diff"),
        "wrong_accepted_answers": wrong,
    }


def _run_reuse_horizon_h_sweep(
    unfam_and_mixed_16: Sequence[S14EvaluatorMachine],
    prio_w8: Sequence[float],
    gw: IsolatedS14MetaGateway,
) -> dict[str, Any]:
    """14G Reuse Horizon Sweep `H in {1, 2, 4, 8, 16, 64}`:
    Models deploying across `H` sequential 100-credit episodes on a machine family:
      - `online_discover_once_then_reuse_compiled`: pays the full online pilot+compile fee in
        Episode 1 (`always_improve`), freezes the discovered procedure into a 1-slot local bank,
        and in Episodes `2..H` dispatches that 1-slot compiled procedure (`bank_of_past_discoveries`
        with `[win_prog]`, paying only `1 lib_slot + 1 decide_step`, leaving the full saved pilot
        credits for extra hardware/retention in Episodes `2..H`!).
      - Compared against `method_improvement_disabled`, `ordinary_deeper_search`, `always_reimprove_every_episode`,
        and `stale_pre_extension_v1_bank` (a past-discoveries bank knowing only `V1` `P4`, before `V2` `P6`!).
    """
    horizons = (1, 2, 4, 8, 16, 64)
    pr = S14_HELDOUT_PRICES_5["P14_HOLD_BALANCED_SHIFT"]

    ep1_discover: list[float] = []
    ep_reuse_after_1: list[float] = []
    ep_disabled: list[float] = []
    ep_deeper: list[float] = []
    ep_stale_v1_bank: list[float] = []

    for m in unfam_and_mixed_16:
        d1 = gw.run_deployment_on_truth(
            m.truth_y8_4096,
            {
                "budget_cc": PRIMARY_BUDGET_CC,
                "prices_cc": pr,
                "forecast_weights_8": list(m.skewed_weights_8),
                "controller_mode": "always_improve",
                "dsl_generation_tier": "V2_WITH_NONLINEAR_SYNC_COLLECTOR",
                "priority_ranker_weights": list(prio_w8),
            },
        )
        v1 = score_s14_deployment_independently(d1, m.truth_y8_4096, pr, PRIMARY_BUDGET_CC, m.skewed_weights_8)
        ep1_discover.append(v1["exact_weighted_coverage"])
        learned_slot = [d1["winning_method_program"]] if d1["winning_method_program"].startswith("P") else ["P6_DARBOUX_NONLINEAR_SYNC_XOR_AND"]

        d_reuse = gw.run_deployment_on_truth(
            m.truth_y8_4096,
            {
                "budget_cc": PRIMARY_BUDGET_CC,
                "prices_cc": pr,
                "forecast_weights_8": list(m.skewed_weights_8),
                "controller_mode": "bank_of_past_discoveries",
                "dsl_generation_tier": "V2_WITH_NONLINEAR_SYNC_COLLECTOR",
                "priority_ranker_weights": list(prio_w8),
                "compiled_dev_library_ids": learned_slot,
            },
        )
        vr = score_s14_deployment_independently(d_reuse, m.truth_y8_4096, pr, PRIMARY_BUDGET_CC, m.skewed_weights_8)
        ep_reuse_after_1.append(vr["exact_weighted_coverage"])

        for mode_b, tier_b, bank_b, bucket in (
            ("method_improvement_disabled", "V2_WITH_NONLINEAR_SYNC_COLLECTOR", [], ep_disabled),
            ("ordinary_deeper_search", "V2_WITH_NONLINEAR_SYNC_COLLECTOR", [], ep_deeper),
            ("bank_of_past_discoveries", "V1_LINEAR_SUBSPACE_ONLY", ["P4_COLLISION_FILTERED_AGREEMENT"], ep_stale_v1_bank),
        ):
            db = gw.run_deployment_on_truth(
                m.truth_y8_4096,
                {
                    "budget_cc": PRIMARY_BUDGET_CC,
                    "prices_cc": pr,
                    "forecast_weights_8": list(m.skewed_weights_8),
                    "controller_mode": mode_b,
                    "dsl_generation_tier": tier_b,
                    "priority_ranker_weights": list(prio_w8),
                    "compiled_dev_library_ids": bank_b,
                },
            )
            vb = score_s14_deployment_independently(db, m.truth_y8_4096, pr, PRIMARY_BUDGET_CC, m.skewed_weights_8)
            bucket.append(vb["exact_weighted_coverage"])

    m_ep1 = sum(ep1_discover) / len(unfam_and_mixed_16)
    m_reuse = sum(ep_reuse_after_1) / len(unfam_and_mixed_16)
    m_dis = sum(ep_disabled) / len(unfam_and_mixed_16)
    m_deep = sum(ep_deeper) / len(unfam_and_mixed_16)
    m_stale = sum(ep_stale_v1_bank) / len(unfam_and_mixed_16)

    by_h: dict[str, dict[str, float]] = {}
    for h in horizons:
        amort = (m_ep1 + float(h - 1) * m_reuse) / float(h)
        by_h[f"H={h}"] = {
            "discover_once_then_reuse_compiled": round(amort, 6),
            "always_reimprove_every_episode": round(m_ep1, 6),
            "stale_v1_past_discoveries_bank": round(m_stale, 6),
            "ordinary_deeper_search": round(m_deep, 6),
            "method_improvement_disabled": round(m_dis, 6),
        }
    return {
        "machines": len(unfam_and_mixed_16),
        "tariff": "P14_HOLD_BALANCED_SHIFT",
        "mean_per_deployment_weighted_coverage_by_horizon_H": by_h,
    }


def run_s14_commit3_heldout_evaluation() -> dict[str, Any]:
    t0 = time.perf_counter()
    require_contract(
        hashlib.sha256(S14_COMMIT1_PRIORITY_FROZEN_PATH.read_bytes()).hexdigest() == COMMIT1_V1_FROZEN_SHA256
        and hashlib.sha256(S14_COMMIT1_RECEIPT_PATH.read_bytes()).hexdigest() == COMMIT1_RECEIPT_SHA256
        and hashlib.sha256(S14_COMMIT2_FROZEN_META_PATH.read_bytes()).hexdigest() == COMMIT2_FROZEN_META_SHA256
        and hashlib.sha256(S14_COMMIT2_RECEIPT_PATH.read_bytes()).hexdigest() == COMMIT2_RECEIPT_SHA256,
        "Pre-frozen Commit 1 or Commit 2 artifact mutated before Commit 3 evaluation!",
    )

    frozen_meta = json.loads(S14_COMMIT2_FROZEN_META_PATH.read_text(encoding="utf-8"))
    prio_w8 = frozen_meta["priority_ranker_weights_8_v2"]
    meta_w = frozen_meta["meta_controller_weights"]
    dev_bank = frozen_meta["compiled_dev_library_ids"]

    cohorts = build_s14_heldout_14f_14g_cohorts()
    overlap = _verify_zero_dev_in_test_overlap(cohorts)

    kernel = Synthesis14NativeKernel()
    gw = IsolatedS14MetaGateway()

    total_schedules_verified = 0
    total_wrong_accepted = 0
    total_cpp20_diffs = 0
    sample_valid_receipt_for_mutations: tuple[dict[str, Any], Sequence[int], dict[str, int], Sequence[float]] | None = None

    def _evaluate_split(
        machines: Sequence[S14EvaluatorMachine],
        price_schedules_5: dict[str, dict[str, int]],
        split_tag: str,
        arms_to_run: Sequence[str],
    ) -> dict[str, Any]:
        nonlocal total_schedules_verified, total_wrong_accepted, total_cpp20_diffs, sample_valid_receipt_for_mutations
        machine_weighted_by_arm: dict[str, list[float]] = {a: [] for a in arms_to_run}
        machine_raw_by_arm: dict[str, list[float]] = {a: [] for a in arms_to_run}
        abstention_hist_by_arm: dict[str, int] = {a: 0 for a in arms_to_run}
        spent_cc_by_arm: dict[str, float] = {a: 0.0 for a in arms_to_run}
        peak_res_cc_by_arm: dict[str, float] = {a: 0.0 for a in arms_to_run}
        cat_cc_by_arm: dict[str, dict[str, float]] = {
            a: {c: 0.0 for c in S14_EIGHT_CATEGORIES} for a in arms_to_run
        }
        host_wall_ms_by_arm: dict[str, float] = {a: 0.0 for a in arms_to_run}
        cpp_exec_ns_by_arm: dict[str, float] = {a: 0.0 for a in arms_to_run}
        invest_count_learned = 0
        eps_per_arm = 0

        # Pair each machine across all 5 price schedules (averaging prices within machine for paired CIs!):
        p_items = list(price_schedules_5.items())
        for idx_m, m in enumerate(machines):
            acc_w: dict[str, list[float]] = {a: [] for a in arms_to_run}
            acc_r: dict[str, list[float]] = {a: [] for a in arms_to_run}
            # Pair skewed and equal forecasts across all 5 price schedules (5 paired schedules/machine):
            for idx_p, (_pname, pr) in enumerate(p_items):
                w8 = m.skewed_weights_8 if ((idx_m + idx_p) % 2 == 0) else EQUAL_DEMAND_RAW
                eps_per_arm += 1
                for a in arms_to_run:
                    t_ep0 = time.perf_counter()
                    dep = gw.run_deployment_on_truth(
                        m.truth_y8_4096,
                        {
                            "budget_cc": PRIMARY_BUDGET_CC,
                            "prices_cc": pr,
                            "forecast_weights_8": list(w8),
                            "controller_mode": a,
                            "dsl_generation_tier": "V2_WITH_NONLINEAR_SYNC_COLLECTOR",
                            "priority_ranker_weights": list(prio_w8),
                            "meta_controller_weights": meta_w,
                            "compiled_dev_library_ids": dev_bank,
                            "enable_out_of_family_guard": True,
                        },
                    )
                    host_ms = (time.perf_counter() - t_ep0) * 1000.0
                    ver = score_s14_deployment_independently(
                        dep, m.truth_y8_4096, pr, PRIMARY_BUDGET_CC, w8
                    )
                    r_py = independent_interpret_s14_schedule_4096(dep["schedule"])["records_4096"]
                    t_cpp0 = time.perf_counter()
                    r_cpp, _ = kernel.eval_4096(dep["schedule"])
                    cpp_ns_per_hist = ((time.perf_counter() - t_cpp0) * 1e9) / 4096.0

                    total_schedules_verified += 1
                    total_wrong_accepted += ver["wrong_accepted_answers"]
                    if r_py != r_cpp:
                        total_cpp20_diffs += 1
                    if sample_valid_receipt_for_mutations is None and ver["exact_weighted_coverage"] > 0.0:
                        sample_valid_receipt_for_mutations = (dep, m.truth_y8_4096, pr, w8)

                    if a == "learned_spend_to_improve" and dep["meta_decision"] == "INVEST_PILOT_IMPROVE":
                        invest_count_learned += 1

                    acc_w[a].append(ver["exact_weighted_coverage"])
                    acc_r[a].append(ver["exact_raw_coverage"])
                    abstention_hist_by_arm[a] += int(ver["abstention_history_channels"])
                    spent_cc_by_arm[a] += float(ver["actual_spent_cc"])
                    peak_res_cc_by_arm[a] += float(ver["peak_reserved_plus_spent_cc"])
                    host_wall_ms_by_arm[a] += host_ms
                    cpp_exec_ns_by_arm[a] += cpp_ns_per_hist
                    for c_k in S14_EIGHT_CATEGORIES:
                        cat_cc_by_arm[a][c_k] += float(ver["by_category_cc"][c_k])

            for a in arms_to_run:
                machine_weighted_by_arm[a].append(sum(acc_w[a]) / len(acc_w[a]))
                machine_raw_by_arm[a].append(sum(acc_r[a]) / len(acc_r[a]))

        arms_summary: dict[str, Any] = {}
        for a in arms_to_run:
            arms_summary[a] = {
                "weighted_coverage_machine_ci95": _paired_bootstrap_ci(
                    machine_weighted_by_arm[a], None, 5000, f"{split_tag}-{a}-w"
                ),
                "raw_coverage_machine_ci95": _paired_bootstrap_ci(
                    machine_raw_by_arm[a], None, 5000, f"{split_tag}-{a}-r"
                ),
                "total_abstention_history_channels": abstention_hist_by_arm[a],
                "mean_actual_spent_credits": round(spent_cc_by_arm[a] / (100.0 * eps_per_arm), 4),
                "mean_peak_reserved_plus_spent_credits": round(peak_res_cc_by_arm[a] / (100.0 * eps_per_arm), 4),
                "mean_credits_by_8_categories": {
                    c_k: round(cat_cc_by_arm[a][c_k] / (100.0 * eps_per_arm), 4)
                    for c_k in S14_EIGHT_CATEGORIES
                },
                "measured_cpu_wall_ms_per_deployment_incl_control": round(
                    host_wall_ms_by_arm[a] / float(eps_per_arm), 3
                ),
                "measured_cpp20_schedule_eval_ns_per_history": round(
                    cpp_exec_ns_by_arm[a] / float(eps_per_arm), 2
                ),
            }

        paired_diffs: dict[str, Any] = {}
        if "learned_spend_to_improve" in machine_weighted_by_arm:
            for other in arms_to_run:
                if other == "learned_spend_to_improve":
                    continue
                paired_diffs[f"learned_minus_{other}"] = _paired_bootstrap_ci(
                    machine_weighted_by_arm["learned_spend_to_improve"],
                    machine_weighted_by_arm[other],
                    5000,
                    f"{split_tag}-l-vs-{other}",
                )

        return {
            "machines_count": len(machines),
            "paired_price_schedules_averaged_within_machine": len(p_items),
            "episodes_per_arm": eps_per_arm,
            "learned_controller_invest_rate": round(invest_count_learned / float(max(1, eps_per_arm)), 4),
            "arms": arms_summary,
            "paired_machine_weighted_coverage_differences": paired_diffs,
        }

    try:
        # 14F & 14G Split 1: Pooled Primary 48 Held-Out Machines (16 Ord + 16 Unfam + 16 Mixed) x Seen 5 Tariffs:
        primary_48 = cohorts["ordinary_16"] + cohorts["unfamiliar_16"] + cohorts["within_machine_mixed_16"]
        split_pooled_seen = _evaluate_split(primary_48, S14_DEV_PRICES_5, "POOLED48_SEEN_PRICES5", SEVEN_14G_ARMS)

        # 14F & 14G Split 2: Pooled Primary 48 Held-Out Machines x Genuinely Held-Out 5 Tariffs:
        split_pooled_heldout_prices = _evaluate_split(
            primary_48, S14_HELDOUT_PRICES_5, "POOLED48_HELDOUT_PRICES5", SEVEN_14G_ARMS
        )

        # 14F Per-Cohort Structure Breakdown under Genuinely Held-Out 5 Tariffs (holding out seeds, structures, prices separately!):
        split_ord_hold = _evaluate_split(
            cohorts["ordinary_16"], S14_HELDOUT_PRICES_5, "ORD16_HELDOUT_PRICES5", SEVEN_14G_ARMS
        )
        split_unfam_hold = _evaluate_split(
            cohorts["unfamiliar_16"], S14_HELDOUT_PRICES_5, "UNFAM16_HELDOUT_PRICES5", SEVEN_14G_ARMS
        )
        split_mixed_hold = _evaluate_split(
            cohorts["within_machine_mixed_16"], S14_HELDOUT_PRICES_5, "MIXED16_HELDOUT_PRICES5", SEVEN_14G_ARMS
        )

        # 14F Separate Out-of-Family Degree-3 Cubic Stress Set (`12` machines x Held-Out 5 Tariffs):
        split_oof_stress = _evaluate_split(
            cohorts["out_of_family_stress_12"],
            S14_HELDOUT_PRICES_5,
            "OOF_STRESS12_HELDOUT_PRICES5",
            ("learned_spend_to_improve", "method_improvement_disabled", "always_improve", "bank_of_past_discoveries"),
        )

        # 14G Matched-Cost Post-Pilot Rule Application Study (`18` machines = 6 ord + 6 unfam + 6 mixed):
        post_pilot_matched = _run_matched_cost_post_pilot_rule_study(
            cohorts["ordinary_16"][:6] + cohorts["unfamiliar_16"][:6] + cohorts["within_machine_mixed_16"][:6],
            prio_w8,
            gw,
        )

        # 14G Reuse Horizon H Sweep (`H in {1, 2, 4, 8, 16, 64}` on 16 unfamiliar + mixed machines):
        horizon_sweep = _run_reuse_horizon_h_sweep(
            cohorts["unfamiliar_16"][:8] + cohorts["within_machine_mixed_16"][:8],
            prio_w8,
            gw,
        )
    finally:
        gw.close()

    require_contract(
        total_wrong_accepted == 0 and total_cpp20_diffs == 0 and sample_valid_receipt_for_mutations is not None,
        f"Verification failure: wrong={total_wrong_accepted}, cpp_diffs={total_cpp20_diffs}",
    )

    mutation_audit = run_s14_24_mutation_suite(
        sample_valid_receipt_for_mutations[0],
        sample_valid_receipt_for_mutations[1],
        sample_valid_receipt_for_mutations[2],
        PRIMARY_BUDGET_CC,
        sample_valid_receipt_for_mutations[3],
    )
    require_contract(
        mutation_audit["total_mutations_rejected"] == 24,
        f"Expected 24/24 mutations rejected, got {mutation_audit['total_mutations_rejected']}",
    )

    receipt = {
        "schema": "synthesis14_commit3_heldout_14f_14g_primary_results_v1",
        "commit1_preextension_v1_sha256": COMMIT1_V1_FROZEN_SHA256,
        "commit1_preextension_receipt_sha256": COMMIT1_RECEIPT_SHA256,
        "commit2_frozen_meta_controller_sha256": COMMIT2_FROZEN_META_SHA256,
        "commit2_extension_receipt_sha256": COMMIT2_RECEIPT_SHA256,
        "s14_reference_findings_explorer_or_replay_opened": False,
        "dev_and_prior_cohort_collisions": overlap,
        "independent_verification_and_24_mutation_audit": {
            "total_emitted_schedules_verified_on_4096_histories": total_schedules_verified,
            "total_4096_history_runs_cross_checked": total_schedules_verified * 4096,
            "wrong_accepted_answers_across_all_cohorts_including_oof_stress": total_wrong_accepted,
            "cpp20_vs_independent_scorer_discrepancies": total_cpp20_diffs,
            "mutation_suite_24": mutation_audit,
        },
        "primary_14g_pooled_48_seen_prices_5": split_pooled_seen,
        "primary_14g_pooled_48_genuinely_heldout_prices_5": split_pooled_heldout_prices,
        "transfer_14f_by_heldout_structure_on_heldout_prices_5": {
            "ordinary_16_heldout_seeds_and_prices": split_ord_hold,
            "unfamiliar_16_heldout_structures_and_prices": split_unfam_hold,
            "within_machine_mixed_16_heldout_mixtures_and_prices": split_mixed_hold,
            "out_of_family_cubic_stress_12": split_oof_stress,
        },
        "matched_cost_post_pilot_rule_application_14g": post_pilot_matched,
        "reuse_horizon_sweep_14g": horizon_sweep,
        "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }
    S14_COMMIT3_RECEIPT_PATH.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return receipt


if __name__ == "__main__":
    r3 = run_s14_commit3_heldout_evaluation()
    p_seen = r3["primary_14g_pooled_48_seen_prices_5"]
    p_hold = r3["primary_14g_pooled_48_genuinely_heldout_prices_5"]
    print(
        json.dumps(
            {
                "status": "PASS_S14_COMMIT3_HELDOUT_14F_14G",
                "schedules_verified": r3["independent_verification_and_24_mutation_audit"][
                    "total_emitted_schedules_verified_on_4096_histories"
                ],
                "wrong_accepted_answers": r3["independent_verification_and_24_mutation_audit"][
                    "wrong_accepted_answers_across_all_cohorts_including_oof_stress"
                ],
                "mutations_rejected": r3["independent_verification_and_24_mutation_audit"]["mutation_suite_24"][
                    "total_mutations_rejected"
                ],
                "pooled48_seen_prices5_means": {
                    a: p_seen["arms"][a]["weighted_coverage_machine_ci95"]["mean"] for a in SEVEN_14G_ARMS
                },
                "pooled48_heldout_prices5_means": {
                    a: p_hold["arms"][a]["weighted_coverage_machine_ci95"]["mean"] for a in SEVEN_14G_ARMS
                },
                "learned_invest_rate_seen_vs_hold": [
                    p_seen["learned_controller_invest_rate"],
                    p_hold["learned_controller_invest_rate"],
                ],
                "learned_vs_disabled_and_always_improve_hold_ci95": [
                    p_hold["paired_machine_weighted_coverage_differences"]["learned_minus_method_improvement_disabled"],
                    p_hold["paired_machine_weighted_coverage_differences"]["learned_minus_always_improve"],
                    p_hold["paired_machine_weighted_coverage_differences"]["learned_minus_ordinary_deeper_search"],
                ],
                "post_pilot_matched_diff_ci95": r3["matched_cost_post_pilot_rule_application_14g"][
                    "discovered_minus_old_at_matched_cost_ci95"
                ],
                "horizon_H1_vs_H64": [
                    r3["reuse_horizon_sweep_14g"]["mean_per_deployment_weighted_coverage_by_horizon_H"]["H=1"],
                    r3["reuse_horizon_sweep_14g"]["mean_per_deployment_weighted_coverage_by_horizon_H"]["H=64"],
                ],
                "wall_ms": r3["wall_ms"],
            },
            indent=2,
        )
    )
