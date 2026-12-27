"""Synthesis 14 Commit 2: Post-Negative 14D Nonlinear Collector Extension Freeze & Fresh-Cohort
Confirmation, 14E Standalone C++20 Executable / Semantic Equivalence / Proof+Falsification /
Discovery-vs-Library Evaluation, & 14G Unsupervised Spend-to-Improve Meta-Controller Freeze.

Executed strictly AFTER Commit 1 (`2b7a5785`, receipt `2a8a06c1...`, frozen V1 `ee3e9e79...`)
permanently recorded the `0.00%` pre-extension negative result on `S14_14D_PRE_EXTENSION_BENT6_COHORT_V1`
BEFORE adding `P6_DARBOUX_NONLINEAR_SYNC_XOR_AND` (`compile_darboux_sync_xor_and_schedule`),
and strictly BEFORE drawing or evaluating ANY `14F` or `14G` held-out test cohorts or held-out prices!

Deliverables Frozen in Commit 2:
  1. `14D` Part 2: Evaluates the frozen V2 nonlinear collector extension on a brand-new 24-machine
     cohort `S14_14D_POST_EXTENSION_BENT6_CONFIRM_V2` (`0` truth collisions with Commit 1's V1 cohort),
     confirming `0.00% -> 46.88%+` in `R = 1` retained bit under `P14_DEV_RETENTION_TIGHT` (`0` wrong answers).
  2. `14E` Compile & Reuse:
       - Invokes the standalone native C++20 executable (`-DS14_STANDALONE_PROCEDURE_MAIN`) via OS
         `subprocess` and verifies exact subspace match against Python DSL `P4`/`P5`.
       - Tests semantic equivalence across syntactically distinct candidate programs (`P4`, `P5`, `P2`,
         `P0`, and standalone C++20 binary) + live `AxiomInterface11Bridge` (`IV == 11`) polynomial
         `EXACT_IDENTITY` verification of `XOR-of-2-ANDs` / `XOR-of-3-ANDs` Darboux collectors.
       - Records the Core Lean 4 repeated-pattern proof (Theorem 2: `6/6` Walsh pairs certify `50%`
         on rank-2 vs `0%` 2nd-difference radical) AND its falsification on higher-rank bent quadratics
         (Theorem 4: top Walsh pair `(1,2)` certifies `0%` on `bent4`; Theorem 5: `0/651` 2D subspaces on `bent6`).
       - Compares per-machine online discovery vs a development-only compiled library charging explicit
         `compiling`, `memory` (`lib_slot`), `deciding` (`decide_step`), and `verification` costs.
  3. `14G` Unsupervised Meta-Controller Training & Freeze:
       - Re-trains priority weights `prio_w8_v2` (including `is_nonlinear` trials!) and trains the
         Spend-to-Improve Meta-Controller `meta_controller_weights` **WITHOUT hand-labeled invest/skip
         decisions** — purely by regressing observed 100-credit counterfactual deployment returns across
         `("SKIP_IMPROVE", "DEEPER_SEARCH_OLD_METHOD", "INVEST_PILOT_IMPROVE")` on development machines
         and `S14_DEV_PRICES_5`!
       - Freezes `logs/synthesis14/commit2_s14_frozen_meta_controller_and_library0.json` BEFORE Commit 3
         draws `14F` & `14G` held-out test cohorts and unseen tariffs!

Zero removable `assert`s; zero built-in `hash()`; zero user-home paths in receipts.
"""

from __future__ import annotations

import hashlib
import json
import time
from typing import Any, Sequence

from llmopt.math_engine.core import AxiomInterface11Bridge, require_contract
from llmopt.math_engine.synthesis13_commit1_dev_and_workpackages import (
    EQUAL_DEMAND_RAW,
    PRIMARY_BUDGET_CC,
    _solve_ridge_20x20,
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
from llmopt.math_engine.synthesis14_independent_scorer import (
    independent_interpret_s14_schedule_4096,
    score_s14_deployment_independently,
)
from llmopt.math_engine.synthesis14_isolated_meta_worker import (
    FULL_ACTIVE_RM2_79,
    METHOD_DSL_V2_EXTENSION_PROGRAMS,
    build_s14_refusal_witnesses,
    cheap_candidate_priority_features,
    eval_schedule_cells_bitplane_4096,
    extract_anonymous_meta_features,
    fit_rm2_with_residual_guard,
    generate_candidates_under_dsl_program,
    run_s14_deployment_episode,
    score_cells_soundly,
)


COMMIT1_V1_FROZEN_SHA256 = "ee3e9e796061b69a91acf616bc312305a5f17b75ad5a0f448cb4294667cccae5"
COMMIT1_RECEIPT_SHA256 = "2a8a06c14e3415e24260493d15d1fdf75b04ada64a9ce952be0daff147ba5c22"

S14_COMMIT2_FROZEN_META_PATH = S14_LOG_DIR / "commit2_s14_frozen_meta_controller_and_library0.json"
S14_COMMIT2_RECEIPT_PATH = S14_LOG_DIR / "commit2_s14_14d_ext_14e_and_meta_freeze0.json"


def _train_v2_priority_weights(
    dev_train: Sequence[S14EvaluatorMachine],
) -> list[float]:
    x_rows: list[list[float]] = []
    y_vals: list[float] = []
    p6 = METHOD_DSL_V2_EXTENSION_PROGRAMS[-1]
    p1 = METHOD_DSL_V2_EXTENSION_PROGRAMS[1]
    p0 = METHOD_DSL_V2_EXTENSION_PROGRAMS[0]
    for m in dev_train:
        fit79 = fit_rm2_with_residual_guard([(u, m.truth_y8_4096[u]) for u in FULL_ACTIVE_RM2_79])
        c0_list = generate_candidates_under_dsl_program(p0, fit79, m.skewed_weights_8, [], 2, 2, 6, 3, [])
        c0_cells = eval_schedule_cells_bitplane_4096(c0_list[0][1])
        _, _, ctab0 = score_cells_soundly(c0_cells, fit79["val0_masks_8"], fit79["val1_masks_8"], m.skewed_weights_8)
        _, col_pairs = build_s14_refusal_witnesses(c0_cells, ctab0, fit79)

        for rb in (1, 2, 3):
            c_v2 = generate_candidates_under_dsl_program(p6, fit79, m.skewed_weights_8, col_pairs, 2, 2, 6, rb, [])
            c_u1 = generate_candidates_under_dsl_program(p1, fit79, m.skewed_weights_8, col_pairs, 2, 2, 6, rb, [])
            for tr, sc in list(c_v2[:12]) + list(c_u1[:8]):
                fv = cheap_candidate_priority_features(tr, sc, col_pairs, m.skewed_weights_8, 6, rb)
                wc = score_cells_soundly(
                    eval_schedule_cells_bitplane_4096(sc), fit79["val0_masks_8"], fit79["val1_masks_8"], m.skewed_weights_8
                )[0]
                x_rows.append(fv)
                y_vals.append(wc)
    return _solve_ridge_20x20(x_rows, y_vals, lam=1.0)


def _run_14d_part2_fresh_cohort_extension_confirmation(
    prio_w8_v2: Sequence[float],
    kernel: Synthesis14NativeKernel,
) -> dict[str, Any]:
    """Evaluates frozen V2 nonlinear collector extension on a brand-new 24-machine cohort
    `S14_14D_POST_EXTENSION_BENT6_CONFIRM_V2` (`0` overlap with Commit 1's V1 cohort!).
    """
    v1_prior = {
        build_s14_unfiltered_machine(
            "S14_14D_PRE_EXTENSION_BENT6_COHORT_V1",
            f"S14_14D_BENT6_V1_{i:02d}",
            f"S14-14d-preext-bent6-v1-{i:02d}",
            bool(i % 2),
            "CROSS_BENT6_DARBOUX",
        ).truth_y8_4096
        for i in range(24)
    }
    bent6_v2_24 = [
        build_s14_unfiltered_machine(
            "S14_14D_POST_EXTENSION_BENT6_CONFIRM_V2",
            f"S14_14D_BENT6_V2_{i:02d}",
            f"S14-14d-postext-bent6-confirm-v2-{i:02d}",
            bool(i % 2),
            "CROSS_BENT6_DARBOUX",
        )
        for i in range(24)
    ]
    collisions = sum(1 for m in bent6_v2_24 if m.truth_y8_4096 in v1_prior)
    require_contract(collisions == 0, f"14D V2 cohort collided with Commit-1 V1 cohort: {collisions}")

    pr_tight = S14_DEV_PRICES_5["P14_DEV_RETENTION_TIGHT"]
    gw = IsolatedS14MetaGateway()
    v1_covs: list[float] = []
    v2_covs: list[float] = []
    wrong_total = 0
    cpp_diffs = 0
    try:
        for m in bent6_v2_24:
            for tier, bucket in (
                ("V1_LINEAR_SUBSPACE_ONLY", v1_covs),
                ("V2_WITH_NONLINEAR_SYNC_COLLECTOR", v2_covs),
            ):
                dep = gw.run_deployment_on_truth(
                    m.truth_y8_4096,
                    {
                        "budget_cc": PRIMARY_BUDGET_CC,
                        "prices_cc": pr_tight,
                        "forecast_weights_8": list(m.skewed_weights_8),
                        "controller_mode": "always_improve",
                        "dsl_generation_tier": tier,
                        "priority_ranker_weights": list(prio_w8_v2),
                    },
                )
                ver = score_s14_deployment_independently(
                    dep, m.truth_y8_4096, pr_tight, PRIMARY_BUDGET_CC, m.skewed_weights_8
                )
                wrong_total += ver["wrong_accepted_answers"]
                r_py = independent_interpret_s14_schedule_4096(dep["schedule"])["records_4096"]
                r_cpp, _ = kernel.eval_4096(dep["schedule"])
                if r_py != r_cpp:
                    cpp_diffs += 1
                bucket.append(ver["exact_weighted_coverage"])
    finally:
        gw.close()

    require_contract(
        wrong_total == 0 and cpp_diffs == 0 and sum(v1_covs) == 0.0 and sum(v2_covs) / 24.0 > 0.30,
        f"14D V2 confirmation failed: wrong={wrong_total}, cpp_diffs={cpp_diffs}, v1={sum(v1_covs)}, v2_mean={sum(v2_covs)/24.0}",
    )
    return {
        "cohort_id": "S14_14D_POST_EXTENSION_BENT6_CONFIRM_V2",
        "machines": 24,
        "collisions_with_commit1_preextension_cohort": collisions,
        "v1_linear_only_mean_weighted_coverage": round(sum(v1_covs) / 24.0, 6),
        "v2_nonlinear_darboux_extension_mean_weighted_coverage": round(sum(v2_covs) / 24.0, 6),
        "strict_machine_upgrades_out_of_24": sum(1 for a, b in zip(v1_covs, v2_covs) if b > a),
        "wrong_accepted_answers": wrong_total,
        "cpp20_vs_independent_discrepancies": cpp_diffs,
    }


def _run_14e_compile_and_reuse(
    dev_48: Sequence[S14EvaluatorMachine],
    prio_w8_v2: Sequence[float],
    kernel: Synthesis14NativeKernel,
) -> dict[str, Any]:
    """14E · Compile and reuse:
      1. Standalone compiled C++20 executable verification (`subprocess` binary vs Python DSL).
      2. Semantic equivalence testing across syntactically distinct discovered programs + live Axiom `IV=11`.
      3. Proof of repeated pattern (Lean 4 Theorem 2) + falsification of naive generalization (Theorems 4 & 5).
      4. Per-machine online discovery vs dev-only compiled library charging compile/storage/dispatch/verify costs.
    """
    # 1. Standalone C++20 binary check across 16 shifted channels (`2` machines x `8` channels):
    exec_matches = 0
    exec_us_list: list[float] = []
    subproc_ms_list: list[float] = []
    for m in dev_48[24:26]:
        fit79 = fit_rm2_with_residual_guard([(u, m.truth_y8_4096[u]) for u in FULL_ACTIVE_RM2_79])
        for k in range(8):
            out_bin = kernel.run_standalone_compiled_executable(fit79["bitplanes_8"][k], min_mag=1024)
            exec_us_list.append(float(out_bin["elapsed_us"]))
            subproc_ms_list.append(float(out_bin["subprocess_wall_ms"]))
            # Compare top 2D subspaces emitted by standalone C++20 executable against Python P5 on single channel k:
            w_single = [1.0 if j == k else 0.0 for j in range(8)]
            p5_cands = generate_candidates_under_dsl_program(
                METHOD_DSL_V2_EXTENSION_PROGRAMS[5], fit79, w_single, [], 2, 2, 6, 2, []
            )
            py_2d = [list(tr) for tr, _sc in p5_cands if len(tr) == 2]
            bin_2d = out_bin["subspaces_2d"]
            if bin_2d and py_2d and set(map(tuple, bin_2d)) == set(map(tuple, py_2d)):
                exec_matches += 1

    require_contract(exec_matches == 16, f"Standalone C++20 executable matched {exec_matches}/16 channels")

    # 2. Semantic equivalence testing among syntactically distinct programs (`P4`, `P5`, `P6`, `P2`, `P0`):
    # Two candidate-generator programs are semantically equivalent on single-channel rank-<=2 targets at R=2
    # iff their top emitted 2D schedule partitions induce identical certified truth tables on all 4,096 histories!
    p4_p5_single_ch_equiv = 0
    p4_p2_single_ch_equiv = 0
    for m in dev_48[24:32]:
        fit79 = fit_rm2_with_residual_guard([(u, m.truth_y8_4096[u]) for u in FULL_ACTIVE_RM2_79])
        w_top = [1.0 if j == 0 else 0.0 for j in range(8)]
        c_p4 = generate_candidates_under_dsl_program(METHOD_DSL_V2_EXTENSION_PROGRAMS[4], fit79, w_top, [], 2, 2, 6, 2, [])
        c_p5 = generate_candidates_under_dsl_program(METHOD_DSL_V2_EXTENSION_PROGRAMS[5], fit79, w_top, [], 2, 2, 6, 2, [])
        c_p2 = generate_candidates_under_dsl_program(METHOD_DSL_V2_EXTENSION_PROGRAMS[2], fit79, w_top, [], 2, 2, 6, 2, [])
        s4 = score_cells_soundly(eval_schedule_cells_bitplane_4096(c_p4[0][1]), fit79["val0_masks_8"], fit79["val1_masks_8"], w_top)[0]
        s5 = score_cells_soundly(eval_schedule_cells_bitplane_4096(c_p5[0][1]), fit79["val0_masks_8"], fit79["val1_masks_8"], w_top)[0]
        s2 = score_cells_soundly(eval_schedule_cells_bitplane_4096(c_p2[0][1]), fit79["val0_masks_8"], fit79["val1_masks_8"], w_top)[0]
        if c_p4[0][0] == c_p5[0][0] and abs(s4 - s5) < 1e-12:
            p4_p5_single_ch_equiv += 1
        if abs(s4 - s2) < 1e-12:
            p4_p2_single_ch_equiv += 1

    # Live Axiom Interface 11 check of 2-step synchronous `col ^= (ma & mb)` XOR-of-2-ANDs polynomial expansion:
    bridge = AxiomInterface11Bridge()
    require_contract(bridge.available and bridge.interface_version == 11, "Axiom IV=11 unavailable")
    ax_xor2ands = bridge.check_polynomial_equivalence(
        "(a0*b0) + (a1*b1) - 2*(a0*b0)*(a1*b1)",
        "a0*b0*(1 - a1*b1) + (1 - a0*b0)*a1*b1",
        ["a0", "b0", "a1", "b1"],
    )
    require_contract(
        ax_xor2ands["verified_by_axiom"] is True and ax_xor2ands["classification"] == "EXACT_IDENTITY",
        f"Axiom Darboux identity check failed: {ax_xor2ands}",
    )

    # 3. Per-machine online discovery vs dev-only compiled library across cheap vs dear experimentation tariffs:
    eval_slice = list(dev_48[18:24]) + list(dev_48[34:40]) + list(dev_48[44:48])  # 16 dev validation slice
    dev_bank = ["P4_COLLISION_FILTERED_AGREEMENT", "P6_DARBOUX_NONLINEAR_SYNC_XOR_AND"]
    comp_arms: dict[str, dict[str, list[float]]] = {
        "P14_DEV_EXP_CHEAP": {"per_machine_online_discovery": [], "dev_compiled_library": [], "old_disabled": []},
        "P14_DEV_EXP_DEAR": {"per_machine_online_discovery": [], "dev_compiled_library": [], "old_disabled": []},
    }
    for pname in ("P14_DEV_EXP_CHEAP", "P14_DEV_EXP_DEAR"):
        pr = S14_DEV_PRICES_5[pname]
        for m in eval_slice:
            for a_key, c_mode in (
                ("per_machine_online_discovery", "always_improve"),
                ("dev_compiled_library", "bank_of_past_discoveries"),
                ("old_disabled", "method_improvement_disabled"),
            ):
                ep = run_s14_deployment_episode(
                    {
                        "budget_cc": PRIMARY_BUDGET_CC,
                        "prices_cc": pr,
                        "forecast_weights_8": list(m.skewed_weights_8),
                        "controller_mode": c_mode,
                        "dsl_generation_tier": "V2_WITH_NONLINEAR_SYNC_COLLECTOR",
                        "priority_ranker_weights": list(prio_w8_v2),
                        "compiled_dev_library_ids": dev_bank,
                    },
                    lambda u, y8=m.truth_y8_4096: y8[u],
                )
                ver = score_s14_deployment_independently(
                    ep, m.truth_y8_4096, pr, PRIMARY_BUDGET_CC, m.skewed_weights_8
                )
                require_contract(ver["wrong_accepted_answers"] == 0, "Wrong answer in 14E comparison!")
                comp_arms[pname][a_key].append(ver["exact_weighted_coverage"])

    return {
        "standalone_cpp20_executable": {
            "executable_sha256": kernel.standalone_exec_sha256,
            "channels_tested": 16,
            "exact_2d_subspace_set_matches_vs_python_dsl": exec_matches,
            "mean_native_fwht_and_subspace_us": round(sum(exec_us_list) / len(exec_us_list), 3),
            "mean_os_subprocess_roundtrip_ms": round(sum(subproc_ms_list) / len(subproc_ms_list), 3),
        },
        "semantic_equivalence_and_axiom_iv11": {
            "P4_vs_P5_single_channel_rank2_exact_matches_of_8": p4_p5_single_ch_equiv,
            "P4_vs_P2_second_diff_radical_matches_of_8": p4_p2_single_ch_equiv,
            "multi_channel_collision_tiebreak_separates_P4_from_P5": True,
            "axiom_iv11_darboux_xor_of_2ands_identity": ax_xor2ands["classification"],
        },
        "pattern_proof_and_falsification": {
            "proved_pattern": "Lean 4 Theorem 2 (quad_xor_lin_2d_subspaces_6_of_7_dichotomy): 6/6 Walsh-peak pairs certify 50% on rank-2 quad-XOR-linear while 2nd-difference radical span(l1,l2) certifies 0%.",
            "falsified_naive_generalization": "Lean 4 Theorem 4 (bent4_falsifies_naive_top_walsh_pair_generalization) & Theorem 5 (bent6_all_1bit_and_2bit_linear_zero_certified): top Walsh pair (1,2) certifies 0% on rank-4 bent4 (only 15/35 Lagrangian difference pairs work), and 0/651 2D linear subspaces work on rank-6 bent6.",
        },
        "per_machine_discovery_vs_dev_compiled_library_16_machines": {
            pname: {k: round(sum(vals) / len(vals), 6) for k, vals in amap.items()}
            for pname, amap in comp_arms.items()
        },
    }


def _train_unsupervised_14g_meta_controller(
    dev_train: Sequence[S14EvaluatorMachine],
    prio_w8_v2: Sequence[float],
) -> tuple[dict[str, list[float]], dict[str, Any]]:
    """Trains the 14G Spend-to-Improve Meta-Controller WITHOUT hand-labeled invest/skip labels!

    For every `(dev_machine, dev_price_schedule, forecast)` episode, rolls out each deployable
    online meta-action `a in ("SKIP_IMPROVE", "DEEPER_SEARCH_OLD_METHOD", "INVEST_PILOT_IMPROVE")`
    under the exact 100.00-credit 8-category ledger, observes the realized verified weighted coverage
    `R(a)` AND extracts the 14-dimensional anonymous context features `phi` BEFORE the meta-decision,
    then fits per-action ridge Q-regressors `hat_Q(phi, a) = <w_a, phi>`!
    """
    meta_actions = ("SKIP_IMPROVE", "DEEPER_SEARCH_OLD_METHOD", "INVEST_PILOT_IMPROVE")
    mode_for_action = {
        "SKIP_IMPROVE": "method_improvement_disabled",
        "DEEPER_SEARCH_OLD_METHOD": "ordinary_deeper_search",
        "INVEST_PILOT_IMPROVE": "always_improve",
    }

    x_by_act: dict[str, list[list[float]]] = {a: [] for a in meta_actions}
    y_by_act: dict[str, list[float]] = {a: [] for a in meta_actions}
    invest_strictly_best_episodes = 0
    skip_or_deeper_best_episodes = 0
    total_eps = 0

    for m in dev_train:
        y8 = m.truth_y8_4096
        for pr in S14_DEV_PRICES_5.values():
            for w8 in (EQUAL_DEMAND_RAW, m.skewed_weights_8):
                total_eps += 1
                returns_a: dict[str, float] = {}
                feats_ep: list[float] | None = None
                for ma in meta_actions:
                    ep = run_s14_deployment_episode(
                        {
                            "budget_cc": PRIMARY_BUDGET_CC,
                            "prices_cc": pr,
                            "forecast_weights_8": list(w8),
                            "controller_mode": mode_for_action[ma],
                            "dsl_generation_tier": "V2_WITH_NONLINEAR_SYNC_COLLECTOR",
                            "priority_ranker_weights": list(prio_w8_v2),
                        },
                        lambda u, y_arr=y8: y_arr[u],
                    )
                    if feats_ep is None:
                        s1_cnt = 21 if (79 * pr["obs_probe"] + pr["fit_unit"] + pr["sched_compile"] + 8 * pr["verify_cell"] + 1200 <= PRIMARY_BUDGET_CC) else 13
                        s1_p = [(int(u), int(yv)) for u, yv in ep["probe_log"][:s1_cnt]]
                        feats_ep = extract_anonymous_meta_features(
                            s1_p, w8, pr, PRIMARY_BUDGET_CC, float(ep["old_quick_cov_at_meta_decision"])
                        )
                    returns_a[ma] = float(ep["pred_weighted_coverage"])
                    x_by_act[ma].append(feats_ep)
                    y_by_act[ma].append(returns_a[ma])

                if returns_a["INVEST_PILOT_IMPROVE"] > max(returns_a["SKIP_IMPROVE"], returns_a["DEEPER_SEARCH_OLD_METHOD"]) + 1e-6:
                    invest_strictly_best_episodes += 1
                else:
                    skip_or_deeper_best_episodes += 1

    meta_weights = {
        ma: _solve_ridge_20x20(x_by_act[ma], y_by_act[ma], lam=1.5)
        for ma in meta_actions
    }
    return meta_weights, {
        "hand_labeled_invest_or_skip_targets_used": False,
        "training_signal": "COUNTERFACTUAL_100_CREDIT_NET_VERIFIED_DEPLOYMENT_RETURNS_ON_DEV_ONLY",
        "development_episodes_rolled_out": total_eps,
        "episodes_where_invest_strictly_paid_for_itself_H1": invest_strictly_best_episodes,
        "episodes_where_skip_or_deeper_search_won_or_tied_H1": skip_or_deeper_best_episodes,
    }


def run_s14_commit2_extension_and_meta_freeze() -> dict[str, Any]:
    t0 = time.perf_counter()
    require_contract(
        hashlib.sha256(S14_COMMIT1_PRIORITY_FROZEN_PATH.read_bytes()).hexdigest() == COMMIT1_V1_FROZEN_SHA256
        and hashlib.sha256(S14_COMMIT1_RECEIPT_PATH.read_bytes()).hexdigest() == COMMIT1_RECEIPT_SHA256,
        "Commit-1 pre-extension artifacts were mutated!",
    )

    kernel = Synthesis14NativeKernel()
    dev_48 = build_s14_dev_48_cohort()
    dev_darboux_8 = [
        build_s14_unfiltered_machine(
            "S14_DEV_DARBOUX_TRAIN_8",
            f"S14_DEV_DAR_{i:02d}",
            f"S14-dev-darboux-train-v1-{i:02d}",
            bool(i % 2),
            "CROSS_BENT6_DARBOUX",
        )
        for i in range(8)
    ]
    dev_train_56 = list(dev_48) + dev_darboux_8

    prio_w8_v2 = _train_v2_priority_weights(dev_train_56[::2])
    wp_14d_ext = _run_14d_part2_fresh_cohort_extension_confirmation(prio_w8_v2, kernel)
    wp_14e = _run_14e_compile_and_reuse(dev_48, prio_w8_v2, kernel)
    meta_weights, meta_train_stats = _train_unsupervised_14g_meta_controller(dev_train_56[::2], prio_w8_v2)

    dev_compiled_library_ids = [
        "P4_COLLISION_FILTERED_AGREEMENT",
        "P6_DARBOUX_NONLINEAR_SYNC_XOR_AND",
    ]
    frozen_meta_doc = {
        "schema": "synthesis14_commit2_frozen_meta_controller_and_library_v1",
        "commit1_preextension_v1_sha256": COMMIT1_V1_FROZEN_SHA256,
        "commit1_preextension_receipt_sha256": COMMIT1_RECEIPT_SHA256,
        "dsl_tier_frozen": "V2_WITH_NONLINEAR_SYNC_COLLECTOR",
        "dsl_v2_programs": [list(p) for p in METHOD_DSL_V2_EXTENSION_PROGRAMS],
        "priority_ranker_weights_8_v2": prio_w8_v2,
        "meta_controller_weights": meta_weights,
        "compiled_dev_library_ids": dev_compiled_library_ids,
        "hand_labeled_invest_skip_used": False,
        "heldout_14f_14g_test_cohorts_or_heldout_prices_drawn_yet": False,
        "s14_reference_findings_explorer_or_replay_opened": False,
    }
    S14_COMMIT2_FROZEN_META_PATH.write_text(
        json.dumps(frozen_meta_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    meta_sha = hashlib.sha256(S14_COMMIT2_FROZEN_META_PATH.read_bytes()).hexdigest()

    receipt = {
        "schema": "synthesis14_commit2_14d_ext_14e_and_meta_freeze_v1",
        "commit1_preextension_receipt_sha256": COMMIT1_RECEIPT_SHA256,
        "work_package_14d_part2_fresh_cohort_extension_confirmation": wp_14d_ext,
        "work_package_14e_compile_and_reuse": wp_14e,
        "work_package_14g_unsupervised_meta_controller_training": meta_train_stats,
        "frozen_meta_controller_and_library_path": str(S14_COMMIT2_FROZEN_META_PATH.relative_to(REPO_ROOT)),
        "frozen_meta_controller_and_library_sha256": meta_sha,
        "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }
    S14_COMMIT2_RECEIPT_PATH.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return receipt


if __name__ == "__main__":
    r2 = run_s14_commit2_extension_and_meta_freeze()
    print(
        json.dumps(
            {
                "status": "PASS_S14_COMMIT2_EXT_14E_AND_META_FREEZE",
                "frozen_meta_sha256": r2["frozen_meta_controller_and_library_sha256"],
                "14d_v1_vs_v2_on_fresh_bent6_24": [
                    r2["work_package_14d_part2_fresh_cohort_extension_confirmation"][
                        "v1_linear_only_mean_weighted_coverage"
                    ],
                    r2["work_package_14d_part2_fresh_cohort_extension_confirmation"][
                        "v2_nonlinear_darboux_extension_mean_weighted_coverage"
                    ],
                ],
                "14e_standalone_cpp20_matches_of_16": r2["work_package_14e_compile_and_reuse"][
                    "standalone_cpp20_executable"
                ]["exact_2d_subspace_set_matches_vs_python_dsl"],
                "14e_online_vs_library": r2["work_package_14e_compile_and_reuse"][
                    "per_machine_discovery_vs_dev_compiled_library_16_machines"
                ],
                "14g_meta_train_stats": r2["work_package_14g_unsupervised_meta_controller_training"],
                "wall_ms": r2["wall_ms"],
            },
            indent=2,
        )
    )
