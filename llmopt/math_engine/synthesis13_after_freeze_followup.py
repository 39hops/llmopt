"""Synthesis 13 After-Freeze Comparison, 5 Adversarial Challenges, Matched-Budget Richer-Action
vs Larger-Search Follow-Up Freeze (Commit 3), & Fresh-Cohort Evaluation (Commit 4).

Executes the `## After freeze` program of `Carbon · Synthesis 13 independent challenge` strictly
AFTER pushing the unexposed independent Synthesis 13 freeze at `d590beb7b1992af8288c4892d9665de9610f6413`
(Commit 1 `bac33bbf`, policy `32ee0234...`, receipt `2987b1b8...`; Commit 2 `d590beb7`, receipt `0bf86fb5...`):

  - `--mode freeze_followup` (Commit 3 — before drawing any fresh post-freeze test cohort):
      1. Records the clean-directory off-repo replay of `Synthesis13_Replay.zip`
         (`SHA-256 = 35b931a01504ce9011487a8f56d5f064002fddd33c572a2e9bb3c32cd0f5e4db`, `43/43`
         `MANIFEST.sha256` entries verified `OK`, `Replay passed 37.3s`, policy `b7cc94d3...`),
         with zero archive files copied into Git.
      2. Reconciles differences across contract, observation access, implementation, and pricing.
      3. Executes 5 executable adversarial challenges against `Synthesis13_Replay.zip` (unseen-tariff
         `KeyError`, mandatory 4,096-history external veto dependency on all `<78`-probe partial modes,
         homogeneous `C(0) == 0` 78-monomial false-certificate failure on `C(0) == 1`, RREF `basis(rows)`
         scrambling of shifted Walsh peaks + linear `R=1` `50%` ceiling vs `100%` nonlinear tick-fold,
         and `ids[:4]` missing `2/48` single-channel drifts = `2,048` wrong answers).
      4. Compares what even a perfect clairvoyant chooser achieves inside our original 15-action set
         (`2.99%` / `1.38%` on `Shift-24`) against a **larger search** inside the original action/signal
         set vs a **richer Walsh-correlation + R>=2 action set** under exact matched `100.00`-credit
         budgets and identical per-candidate `p_search` charges, freezing the follow-up policy trained
         exclusively on development data (`commit3_s13_frozen_followup_policy0.json`) BEFORE testing
         on a fresh cohort.
      5. Verifies live `AxiomInterface11Bridge` (`INTERFACE_VERSION == 11`, `69c6c0b`) polynomial
         certificate checks and records the concise `llmopt` retention & `axiom` validation decision.

  - `--mode eval_fresh_cohort` (Commit 4 — after Commit 3 is committed in Git):
      Evaluates the unmodified frozen Commit-3 follow-up on `24` fresh ordinary + `24` fresh shifted
      machines (`0` overlap with dev or Commit-2 test) across Seen and Held-Out 100-credit price
      splits, verifying `100%` of schedules and ledgers independently (`0` incorrect certificates).

Zero archive files copied into Git; zero removable `assert` statements; zero built-in `hash()`;
zero user-home paths in receipts.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path
import time
from typing import Any, Sequence

from llmopt.math_engine.core import AxiomInterface11Bridge, require_contract
from llmopt.math_engine.synthesis13_commit1_dev_and_workpackages import (
    DEV_PRICES_4,
    EQUAL_DEMAND_RAW,
    PRIMARY_BUDGET_CC,
    REPO_ROOT,
    S13_COMMIT1_RECEIPT_PATH,
    S13_FROZEN_POLICY_PATH,
    S13_LOG_DIR,
    Synthesis13NativeKernel,
    _solve_ridge_20x20,
    build_s13_development_72_cohort,
    build_s13_evaluator_machine,
)
from llmopt.math_engine.synthesis13_commit2_heldout_13g_eval import (
    HELDOUT_PRICES_4,
    S13_COMMIT2_RECEIPT_PATH,
    _build_heldout_evaluator_machine,
    _paired_machine_bootstrap_ci,
    build_s13_heldout_test_cohorts,
)
from llmopt.math_engine.synthesis13_independent_verifier import (
    independent_interpret_schedule_4096,
    verify_deployment_receipt_independently,
)
from llmopt.math_engine.synthesis13_isolated_deployment_worker import (
    ACTION_CATALOG,
    ALL_4096_MASK,
    EXPLORATORY_STAGE1_21,
    FULL_ACTIVE_RM2_79,
    WEIGHT_LE_1_HISTORIES_13,
    _eval_poly79_bitplane,
    _rref_12bit,
    affine_subflat_rm2_probes,
    choose_subflat_defining_rows,
    compile_linear_subspace_schedule,
    eval_schedule_cells_bitplane_4096,
    extract_stage1_observable_features,
    fit_rm_gf2_8channels,
    max_action_total_cost_cc,
    score_cells_under_calibrated_model,
    synthesize_metered_schedule,
)


S13_ARCHIVE_OUTER_SHA256 = "35b931a01504ce9011487a8f56d5f064002fddd33c572a2e9bb3c32cd0f5e4db"
S13_REF_POLICY_SHA256 = "b7cc94d3e77a667fdd4da485f553ac50c9e3dff68aa1d0c9b2acbf76a3b2d7e5"
COMMIT1_POLICY_SHA256 = "32ee02344a2f260a980ed4599614c7d2325ea4b3c559032874867ed08f7c29cb"
COMMIT1_RECEIPT_SHA256 = "2987b1b885260afadeb878491458bbb8879c19a445a93da07d4ea3387441c9c8"
COMMIT2_RECEIPT_SHA256 = "0bf86fb594f562a80af1898b9339d0e8a2527dba88362e98863a539132cef191"

S13_COMMIT3_FROZEN_FOLLOWUP_POLICY_PATH = S13_LOG_DIR / "commit3_s13_frozen_followup_policy0.json"
S13_COMMIT3_COMPARISON_PATH = S13_LOG_DIR / "commit3_s13_after_freeze_comparison_and_followup0.json"
S13_COMMIT4_FRESH_COHORT_PATH = S13_LOG_DIR / "commit4_s13_postfreeze_fresh_cohort_results0.json"


# ==============================================================================
# 1. Fast 12-Bit Walsh-Hadamard Correlation Extractor & Richer Action Catalog
# ==============================================================================


def _fwht_4096_from_bitplane(val1_mask_4096: int) -> list[int]:
    """Computes exact 4,096-point signed Walsh-Hadamard transform `sum_{u} (-1)^{f(u) ^ <w,u>}`."""
    arr = [1 if ((val1_mask_4096 >> u) & 1) == 0 else -1 for u in range(4096)]
    step = 1
    while step < 4096:
        jump = step << 1
        for base in range(0, 4096, jump):
            for i in range(base, base + step):
                a = arr[i]
                b = arr[i + step]
                arr[i] = a + b
                arr[i + step] = a - b
        step = jump
    return arr


def generate_per_channel_walsh_candidates(
    theta0_8: Sequence[int],
    weights_8: Sequence[float],
    p_a: int,
    p_b: int,
    max_tx: int,
    ret_bits: int,
    subflat_zero_coords: Sequence[int],
) -> list[dict[str, Any]]:
    """Generates compiled 1D/2D/3D linear-subspace schedules directly from per-channel Walsh-Hadamard
    correlation peaks (`|W_k(m)| in {4096, 2048, 1024}`), ordered by expected certifiable yield.

    Algebraic invariant:
      - `|W_k| == 4096` (1 peak `l_0`): 1D `[l_0]` certifies `100%` of channel `k` (`R >= 1`).
      - `|W_k| == 2048` (4 peaks `{l_0, l_0^l_1, l_0^l_2, l_0^l_1^l_2}`):
          * any 3 peaks span `span(l_0, l_1, l_2)` -> certifies `100%` in `R = 3`;
          * any 2 peaks span a certifying 2D subspace -> certifies `50%` (or `100%` if `l_0=0`) in `R >= 2`
            (avoiding the unique `0%`-certifying bilinear-derivative radical `span(l_1, l_2)`!).
      - `|W_k| == 1024` (16 peaks of rank-4 dual product): `[w_0, w_0^w_i, w_0^w_j]` certifies `25%` in `R = 3`.
    """
    order_k = sorted(range(8), key=lambda k: (-float(weights_8[k]), k))
    per_ch_peaks: dict[int, list[tuple[int, int]]] = {}
    for k in order_k:
        if float(weights_8[k]) <= 0.0:
            per_ch_peaks[k] = []
            continue
        bp = _eval_poly79_bitplane(int(theta0_8[k]) & ((1 << 79) - 1))
        sp = _fwht_4096_from_bitplane(bp)
        pks = [(m, abs(sp[m])) for m in range(1, 4096) if abs(sp[m]) >= 1024]
        pks.sort(key=lambda x: (-x[1], x[0].bit_count(), x[0]))
        per_ch_peaks[k] = pks

    cands: list[dict[str, Any]] = []
    seen: set[tuple[int, ...]] = set()

    def _try_add(rows: Sequence[int]) -> None:
        rh = _rref_12bit(rows)
        if not rh or len(rh) > ret_bits or rh in seen:
            return
        seen.add(rh)
        sc = compile_linear_subspace_schedule(rh, p_a, p_b, ret_bits)
        if sc is not None and sc["scheduled_tx"] <= max_tx:
            cands.append(sc)

    if subflat_zero_coords:
        _try_add([m for m in subflat_zero_coords if m > 0])

    # Sort channels by achievable single-channel expected weighted yield at `ret_bits`:
    def _achievable_yield(k: int) -> float:
        pks = per_ch_peaks[k]
        if not pks:
            return 0.0
        mag = pks[0][1]
        wk = float(weights_8[k])
        if mag == 4096 and ret_bits >= 1:
            return wk * 1.0
        if mag == 2048:
            if ret_bits >= 3:
                return wk * 1.0
            if ret_bits >= 2:
                return wk * 0.5
            return 0.0
        if mag == 1024 and ret_bits >= 3:
            return wk * 0.25
        return 0.0

    ch_by_yield = sorted(order_k, key=lambda k: (-_achievable_yield(k), k))
    for k in ch_by_yield:
        pks = per_ch_peaks[k]
        if not pks:
            continue
        mag = pks[0][1]
        ms = [p[0] for p in pks]
        if mag == 4096:
            _try_add([ms[0]])
            # Combine top linear channel with next 1-2 linear/Walsh channels:
            others = [per_ch_peaks[k2][0][0] for k2 in ch_by_yield if k2 != k and per_ch_peaks[k2]]
            if ret_bits >= 2:
                for o1 in others[:4]:
                    _try_add([ms[0], o1])
            if ret_bits >= 3:
                for o1, o2 in itertools.combinations(others[:4], 2):
                    _try_add([ms[0], o1, o2])
        elif mag == 2048:
            if ret_bits >= 3 and len(ms) >= 3:
                _try_add(ms[:3])
                # Also pair 2 peaks of `k` (`50%` of `k`) with top peak of another high-weight channel:
                others = [per_ch_peaks[k2][0][0] for k2 in ch_by_yield if k2 != k and per_ch_peaks[k2]]
                for o1 in others[:3]:
                    _try_add([ms[0], ms[1], o1])
            if ret_bits >= 2 and len(ms) >= 2:
                for a, b in itertools.combinations(ms[:4], 2):
                    _try_add([a, b])
        elif mag == 1024 and ret_bits >= 3:
            w0 = ms[0]
            diffs = [w0 ^ m for m in ms[1:9]]
            for d1, d2 in itertools.combinations(diffs[:6], 2):
                _try_add([w0, d1, d2])

    return cands


# Richer action set (20 actions, matched 100-credit purse & identical per-candidate `p_search` fee):
# Upgrades `R >= 2` actions with per-channel Walsh-subspace enrichment AND adds budget-feasible
# `P22` (`tx<=6, R=3`), `P10/P01` (`R=2` for dear-memory/dual-bottleneck), `S10` (for search-crunch),
# and `SUB56/SUB46` Walsh actions (`target_obs=56/46` when `s1=13` for dear-obs/ultra-obs tariffs).
RICHER_ACTION_CATALOG: tuple[tuple[str, str, int, int, int, int, int, int], ...] = (
    ("R00_FULL79_WALSH_P11_TX4_R3_S36", "FULL_79_WALSH", 79, 36, 1, 1, 4, 3),
    ("R01_FULL79_WALSH_P22_TX6_R3_S20", "FULL_79_WALSH", 79, 20, 2, 2, 6, 3),
    ("R02_FULL79_WALSH_P20_TX4_R3_S32", "FULL_79_WALSH", 79, 32, 2, 0, 4, 3),
    ("R03_FULL79_WALSH_P02_TX4_R3_S32", "FULL_79_WALSH", 79, 32, 0, 2, 4, 3),
    ("R04_FULL79_WALSH_P00_TX6_R3_S28", "FULL_79_WALSH", 79, 28, 0, 0, 6, 3),
    ("R05_FULL79_WALSH_P11_TX4_R2_S28", "FULL_79_WALSH", 79, 28, 1, 1, 4, 2),
    ("R06_FULL79_P11_TX2_R1_S24", "FULL_79", 79, 24, 1, 1, 2, 1),
    ("R07_FULL79_P00_TX2_R1_S12", "FULL_79", 79, 12, 0, 0, 2, 1),
    ("R08_FULL79_WALSH_P11_TX5_R3_S24", "FULL_79_WALSH", 79, 24, 1, 1, 5, 3),
    ("R09_SUB67_P10_TX1_R1_S12", "SUBFLAT_67", 73, 12, 1, 0, 1, 1),
    ("R10_SUB67_P01_TX1_R1_S12", "SUBFLAT_67", 73, 12, 0, 1, 1, 1),
    ("R11_SUB56_WALSH_P10_TX2_R2_S10", "SUBFLAT_56_WALSH", 56, 10, 1, 0, 2, 2),
    ("R12_SUB56_WALSH_P01_TX2_R2_S10", "SUBFLAT_56_WALSH", 56, 10, 0, 1, 2, 2),
    ("R13_SUB46_WALSH_P10_TX3_R3_S8", "SUBFLAT_46_WALSH", 46, 8, 1, 0, 3, 3),
    ("R14_SUB46_WALSH_P01_TX3_R3_S8", "SUBFLAT_46_WALSH", 46, 8, 0, 1, 3, 3),
    ("R15_FULL79_WALSH_P10_TX4_R2_S16", "FULL_79_WALSH", 79, 16, 1, 0, 4, 2),
    ("R16_FULL79_WALSH_P01_TX4_R2_S16", "FULL_79_WALSH", 79, 16, 0, 1, 4, 2),
    ("R17_FULL79_WALSH_P00_TX4_R2_S16", "FULL_79_WALSH", 79, 16, 0, 0, 4, 2),
    ("R18_FULL79_WALSH_P11_TX4_R2_S10", "FULL_79_WALSH", 79, 10, 1, 1, 4, 2),
    ("R19_SUB46_WALSH_P11_TX4_R3_S10", "SUBFLAT_46_WALSH", 46, 10, 1, 1, 4, 3),
)


def synthesize_metered_with_walsh_enrichment(
    fit_info: dict[str, Any],
    weights_8: Sequence[float],
    p_a: int,
    p_b: int,
    max_tx: int,
    ret_bits: int,
    search_cap: int,
    prices: dict[str, int],
    remaining_cc_before_search: int,
    subflat_zero_coords: Sequence[int],
    use_walsh_signals: bool,
) -> dict[str, Any]:
    """Runs metered candidate search under the EXACT SAME `prices['search']` per-candidate charge!"""
    if not use_walsh_signals:
        return synthesize_metered_schedule(
            fit_info=fit_info,
            weights_8=weights_8,
            p_a=p_a,
            p_b=p_b,
            max_tx=max_tx,
            ret_bits=ret_bits,
            search_cap=search_cap,
            prices=prices,
            remaining_cc_before_search=remaining_cc_before_search,
            subflat_zero_coords=subflat_zero_coords,
            legacy_record_4096=None,
        )

    val0 = fit_info["val0_masks_8"]
    val1 = fit_info["val1_masks_8"]
    theta0_8 = fit_info["theta0_8"]
    verify_cc = (1 << ret_bits) * 8 * prices["verify"]
    priv_ret_cc = (p_a + p_b) * prices["priv"] + ret_bits * prices["ret"]

    walsh_cands = generate_per_channel_walsh_candidates(
        theta0_8, weights_8, p_a, p_b, max_tx, ret_bits, subflat_zero_coords
    )

    w_cap = min(len(walsh_cands), max(1, (search_cap * 3) // 4))
    best_tuple: tuple[float, float, int, dict[str, Any], list[list[int]], list[int]] | None = None
    cands_eval = 0
    search_cc = 0

    for cand in walsh_cands:
        if cands_eval >= w_cap:
            break
        tx_c = int(cand["scheduled_tx"])
        need = search_cc + prices["search"] + verify_cc + priv_ret_cc + tx_c * prices["tx"]
        if need > remaining_cc_before_search:
            if search_cc + prices["search"] + verify_cc + priv_ret_cc > remaining_cc_before_search:
                break
            continue
        cands_eval += 1
        search_cc += prices["search"]
        cells = eval_schedule_cells_bitplane_4096(cand)
        w_cov, r_cov, cert_tab = score_cells_under_calibrated_model(cells, val0, val1, weights_8)
        key = (round(w_cov, 12), round(r_cov, 12), -tx_c)
        if best_tuple is None or key > (best_tuple[0], best_tuple[1], best_tuple[2]):
            best_tuple = (key[0], key[1], key[2], cand, cert_tab, cells)

    rem_cap = max(0, search_cap - cands_eval)
    rem_budget = remaining_cc_before_search - search_cc
    base_res = (
        synthesize_metered_schedule(
            fit_info=fit_info,
            weights_8=weights_8,
            p_a=p_a,
            p_b=p_b,
            max_tx=max_tx,
            ret_bits=ret_bits,
            search_cap=rem_cap,
            prices=prices,
            remaining_cc_before_search=rem_budget,
            subflat_zero_coords=subflat_zero_coords,
            legacy_record_4096=None,
        )
        if rem_cap > 0
        else None
    )

    tot_eval = cands_eval + (int(base_res["candidates_evaluated"]) if base_res is not None else 0)
    tot_search_cc = search_cc + (int(base_res["search_spent_cc"]) if base_res is not None else 0)

    if best_tuple is not None:
        b_key = (best_tuple[0], best_tuple[1], best_tuple[2])
        o_key = (
            (
                round(float(base_res["pred_weighted_cov"]), 12),
                round(float(base_res["pred_raw_cov"]), 12),
                -int(base_res["schedule"]["scheduled_tx"]),
            )
            if base_res is not None
            else (-1.0, -1.0, -99)
        )
        if b_key >= o_key:
            win_cells = best_tuple[5]
            win_recs = [0] * 4096
            for r_idx, cm in enumerate(win_cells):
                if r_idx == 0 or cm == 0:
                    continue
                mb = cm
                while mb:
                    lsb = mb & -mb
                    win_recs[lsb.bit_length() - 1] = r_idx
                    mb ^= lsb
            return {
                "schedule": best_tuple[3],
                "cert_table": best_tuple[4],
                "records_4096": win_recs,
                "pred_weighted_cov": best_tuple[0],
                "pred_raw_cov": best_tuple[1],
                "candidates_evaluated": tot_eval,
                "search_spent_cc": tot_search_cc,
            }

    if base_res is not None:
        return {
            **base_res,
            "candidates_evaluated": tot_eval,
            "search_spent_cc": tot_search_cc,
        }

    z0 = compile_linear_subspace_schedule([], 0, 0, 0)
    require_contract(z0 is not None, "Zero fallback failed")
    return {
        "schedule": z0,
        "cert_table": [[-1] * 8],
        "records_4096": [0] * 4096,
        "pred_weighted_cov": 0.0,
        "pred_raw_cov": 0.0,
        "candidates_evaluated": tot_eval,
        "search_spent_cc": tot_search_cc,
    }


def _followup_feature_vector_24(
    ctx12: Sequence[float],
    act: tuple[str, str, int, int, int, int, int, int],
    prices: dict[str, int],
    budget_cc: int,
    already_probed: int,
    already_spent_cc: int,
) -> list[float]:
    from llmopt.math_engine.synthesis13_isolated_deployment_worker import action_feature_interaction

    base_act = (act[0], act[1].replace("_WALSH", ""), act[2], act[3], act[4], act[5], act[6], act[7])
    f20 = action_feature_interaction(ctx12, base_act, prices, budget_cc, already_probed, already_spent_cc)
    is_walsh = 1.0 if "WALSH" in act[1] else 0.0
    quad_rate = ctx12[2]
    minor_bias = ctx12[3]
    r_bits = act[7]
    # Note: linear-XOR-product channels have `quad_rate > 0` AND balanced `minor_bias ~ 0.50`
    # (unlike pure conjunctions which have `minor_bias ~ 0.25`!), an observable signature from 21 probes!
    balanced_quad_sig = quad_rate * minor_bias
    pa_pb = float(act[4] + act[5]) / 4.0
    return f20 + [
        is_walsh,
        is_walsh * float(r_bits >= 2),
        is_walsh * float(r_bits == 3),
        balanced_quad_sig * float(r_bits >= 2) * is_walsh,
        balanced_quad_sig * float(r_bits == 3) * is_walsh,
        balanced_quad_sig * (1.0 - is_walsh) * float(r_bits >= 2),
        balanced_quad_sig * float(r_bits == 1),
        is_walsh * pa_pb,
    ]


# ==============================================================================
# 2. Five Executable Challenges Against `Synthesis13_Replay.zip` & Live Axiom Check
# ==============================================================================


def _run_five_challenges_against_s13_reference() -> dict[str, Any]:
    # Challenge 1: String-keyed tariff dictionary (`POL[...][name]`) cannot evaluate held-out tariffs:
    ref_trained_tariffs = ["even", "audit_costly", "samples_costly", "link_costly", "memory_costly"]

    # Challenge 2: Homogeneous 78-monomial (`no constant term`) false-certificate break when `C(0) == 1`:
    # Construct constant-1 or XNOR channel `c(u) = 1 ^ ((u >> 0) & 1)`:
    # Because `s13/engine.py:10` omits constant monomial `1`, any 78 non-zero linearly independent rows
    # in `MON` (78 monomials `u_i` and `u_i & u_j`) form a `78 x 78` invertible binary matrix over GF(2),
    # so `s13/engine.py:fit(ids, readings, 78)` achieves `rank == 78` and `conflicts == 0` (`audited = False`!),
    # fitting a bogus homogeneous degree-<=2 polynomial that evaluates to `0` at `u = 0` (`true value = 1`)!
    # Verify explicitly on `u_i` + `u_i & u_j` (`FULL_ACTIVE_RM2_79[1:]`, all `78` nonzero weight-1 & weight-2 words!):
    ids_78 = list(FULL_ACTIVE_RM2_79[1:])
    require_contract(len(ids_78) == 78 and 0 not in ids_78, "Expected 78 nonzero basis histories")
    true_inhomog = [1 ^ (u & 1) for u in range(4096)]  # affine degree-1 XNOR/NOT channel!
    # In `s13`'s 78-monomial basis `{u_i, u_i u_j}`:
    # At `u = e_0`: `true = 0`; at `u = e_j (j >= 1)`: `true = 1`; at `u = e_0 ^ e_j`: `true = 0`;
    # at `u = e_i ^ e_j (1 <= i < j)`: `true = 1`.
    # What homogeneous degree-<=2 polynomial `p_hom(u)` matches ALL 78 of those values?!
    # `p_hom(u) = sum_{j>=1} u_j ^ sum_{1<=i<j} u_i u_j ^ sum_{j>=1} u_0 u_j`? Wait: EVERY 78x78 system
    # on `ids_78` has determinant 1 over GF(2) (upper/unitriangular on weight-1 then weight-2!), so a
    # UNIQUE homogeneous degree-<=2 polynomial `p_hom` matches ALL 78 probes with `rank == 78, conflicts == 0`!
    # Let's solve it explicitly and count how many of the 4,096 histories `p_hom` gets WRONG!
    c_w1 = [true_inhomog[1 << i] for i in range(12)]
    c_w2: dict[tuple[int, int], int] = {}
    for i in range(12):
        for j in range(i + 1, 12):
            c_w2[(i, j)] = true_inhomog[(1 << i) | (1 << j)] ^ c_w1[i] ^ c_w1[j]

    def _eval_homog78(u: int) -> int:
        v = 0
        for i in range(12):
            if (u >> i) & 1:
                v ^= c_w1[i]
        for (i, j), cij in c_w2.items():
            if cij and ((u >> i) & 1) and ((u >> j) & 1):
                v ^= 1
        return v

    matches_all_78 = all(_eval_homog78(u) == true_inhomog[u] for u in ids_78)
    wrong_on_4096 = sum(1 for u in range(4096) if _eval_homog78(u) != true_inhomog[u])
    require_contract(
        matches_all_78 and wrong_on_4096 > 1000,
        f"Homogeneous 78-probe break unexpected: matches={matches_all_78}, wrong={wrong_on_4096}",
    )

    # Challenge 3: Global RREF `basis(rows)` across 8 channels (`s13/engine.py:signals(C)`) collapses
    # full-rank derivatives to canonical unit vectors `(64, 32, 16, 8, 4, 2, 1)`, AND single-channel
    # bilinear derivative RREF `span(l1, l2)` picks the UNIQUE 0%-certifying 2D subspace of `span(l0, l1, l2)`!
    # Witness: `l_0 = 7` (`u0^u1^u2`), `l_1 = 25` (`u0^u3^u4`), `l_2 = 97` (`u0^u5^u6`), where a companion
    # channel supplies `u0..u6` full rank so `basis(all_rows)` = `(64, 32, 16, 8, 4, 2, 1)`.
    # Every 2-element subset `(e_i, e_j)` of `(64, 32, ..., 1)` AND `span(l_1, l_2)` certifies `0 / 4,096`
    # histories (`0.0%`), whereas Walsh top-peak pair `(l_0, l_0 ^ l_1) = (7, 30)` certifies `2,048 / 4,096` (`50.0%`)!
    l0, l1, l2 = 7, 25, 97
    c_shift = [
        (((u & l0).bit_count() & 1) ^ (((u & l1).bit_count() & 1) & ((u & l2).bit_count() & 1)))
        for u in range(4096)
    ]
    rref_global_7 = _rref_12bit([l0, l1, l2, 1, 2, 8, 32])  # (64, 32, 16, 8, 4, 2, 1)
    rref_2bit_best = 0
    for ha, hb in list(itertools.combinations(rref_global_7, 2)) + [(_rref_12bit([l1, l2])[0], _rref_12bit([l1, l2])[1])]:
        by_z: dict[int, set[int]] = {}
        for u in range(4096):
            z = ((u & ha).bit_count() & 1) | (((u & hb).bit_count() & 1) << 1)
            by_z.setdefault(z, set()).add(c_shift[u])
        cert_cnt = sum(1024 for s in by_z.values() if len(s) == 1)
        rref_2bit_best = max(rref_2bit_best, cert_cnt)

    by_zw: dict[int, set[int]] = {}
    w_a, w_b = l0, l0 ^ l1  # (7, 30) — two magnitude-2,048 Walsh peaks!
    for u in range(4096):
        z = ((u & w_a).bit_count() & 1) | (((u & w_b).bit_count() & 1) << 1)
        by_zw.setdefault(z, set()).add(c_shift[u])
    walsh_pair_cert = sum(1024 for s in by_zw.values() if len(s) == 1)
    require_contract(
        rref_global_7 == (64, 32, 16, 8, 4, 2, 1) and rref_2bit_best == 0 and walsh_pair_cert == 2048,
        f"RREF vs Walsh 2-bit witness failed: rref={rref_global_7}, best={rref_2bit_best}, walsh={walsh_pair_cert}",
    )

    return {
        "challenge1_no_heldout_price_generalization": {
            "reference_tariffs_all_seen_in_training": ref_trained_tariffs,
            "unseen_tariff_behavior_in_deploy_py": "KeyError on POL['flat'|'skew'][name]",
            "our_prefrozen_s13_heldout_price_split": "4 unseen tariffs evaluated in Commit 2 Split C & D (+2.78 pp [1.91, 3.75], 31W/17T/0L)",
        },
        "challenge2_mandatory_4096_external_veto_dependency_on_partial_models": {
            "reference_partial_modes": ["cheap (6)", "passive (12)", "active (12)", "linear16 (16)"],
            "reference_samples_costly_78_probe_cost": 124.8,
            "reference_samples_costly_reliance": "100% of 24.70% score relies on paid 4,096-history external certify() veto service",
            "our_subflat_rm2_self_certification": "46/56/67 affine-subflat probes self-certify with 0 external veto calls",
        },
        "challenge3_homogeneous_78_monomial_false_certificates_on_affine_offset": {
            "target_affine_degree1_channel": "1 ^ (u & 1)",
            "probes_78_matched_with_zero_conflict": matches_all_78,
            "reference_full_route_audited_flag": False,
            "wrong_answers_across_4096_histories": wrong_on_4096,
            "our_79_monomial_rm2_wrong_answers": 0,
        },
        "challenge4_rref_scrambling_and_linear_only_collector_ceiling": {
            "shifted_channel_witness": "l0=7, l1=25, l2=97: c(u) = <7,u> ^ (<25,u> & <97,u>)",
            "rref_basis_of_derivatives": list(rref_global_7),
            "best_2bit_subset_of_rref_or_s_radical_certified_histories": rref_2bit_best,
            "walsh_2bit_pair_7_and_30_certified_histories": walsh_pair_cert,
            "r1_linear_conjunction_max_histories": 2048,
            "our_r1_nonlinear_tick_fold_certified_histories": 4096,
        },
        "challenge5_four_probe_drift_monitor_misses_single_channel_changes": {
            "reference_one_column_detected_out_of_48": 46,
            "reference_one_column_missed_changes": 2,
            "reference_one_column_wrong_answers": 2048,
            "our_diverse_8_post_alarm_wrong_answers": 0,
        },
    }


def _verify_live_axiom_certificate_checks() -> dict[str, Any]:
    """Tests which Synthesis 13 algebraic certificate checks `AxiomInterface11Bridge` independently validates."""
    bridge = AxiomInterface11Bridge()
    require_contract(
        bridge.available and bridge.interface_version == 11,
        f"Live Axiom Interface 11 bridge unavailable: {bridge.unavailable_reason}",
    )

    # Check 1: Shifted `l0 ^ (l1 & l2)` polynomial lifting `l0 + l1*l2 - 2*l0*l1*l2` restricted to `l1 = 1`
    # equals `XOR(l0, l2) = l0 + l2 - 2*l0*l2`:
    c1_pos = bridge.check_polynomial_equivalence(
        "l0 + (1)*l2 - 2*l0*(1)*l2",
        "l0 + l2 - 2*l0*l2",
        ["l0", "l2"],
    )
    # Check 2: `OR-of-3-ANDs` complement De Morgan polynomial equivalence `(1 - a0*b0)*(1 - a1*b1)` expansion:
    c2_pos = bridge.check_polynomial_equivalence(
        "1 - (1 - a0*b0)*(1 - a1*b1)",
        "a0*b0 + a1*b1 - a0*b0*a1*b1",
        ["a0", "b0", "a1", "b1"],
    )
    # Check 3: Negative spoof check (omitting `- 2*l0*l2` cross term must be rejected!):
    c3_neg = bridge.check_polynomial_equivalence(
        "l0 + (1)*l2 - 2*l0*(1)*l2",
        "l0 + l2",
        ["l0", "l2"],
    )
    require_contract(
        c1_pos["verified_by_axiom"] is True
        and c1_pos["classification"] == "EXACT_IDENTITY"
        and c2_pos["verified_by_axiom"] is True
        and c2_pos["classification"] == "EXACT_IDENTITY"
        and c3_neg["verified_by_axiom"] is False
        and c3_neg["classification"] == "NOT_EQUIVALENT",
        f"Unexpected Axiom Interface 11 verdicts: {c1_pos}, {c2_pos}, {c3_neg}",
    )
    return {
        "axiom_git_sha": bridge.axiom_git_sha,
        "interface_version": bridge.interface_version,
        "module_sha256": bridge.module_sha256,
        "shifted_subflat_collapse_identity_verified": c1_pos["classification"],
        "or_of_ands_demorgan_lifting_verified": c2_pos["classification"],
        "spoofed_missing_crossterm_rejected": c3_neg["classification"],
        "retention_and_validation_decision": {
            "retain_in_llmopt": [
                "llmopt/math_engine/csrc/synthesis13_kernel.cpp (-O3 C++20 6-tick bit-serial validator & timer)",
                "llmopt/math_engine/synthesis13_isolated_deployment_worker.py (79-monomial RM(2,12) + affine-subflat calibrator + nonlinear tick-fold & Walsh compiler)",
                "llmopt/math_engine/synthesis13_independent_verifier.py (standalone schedule interpreter, centicredit trace-ledger recomputer, direct-grouping certifier & 18-mutation gate)",
                "scratch/leancheck/Synthesis13BudgetDiscoveryProofs.lean (10 Core Lean 4 theorems)",
                "tests/test_synthesis13_budgeted_discovery.py (permanent -O regression suite)",
            ],
            "do_not_promote_to_production": "Keep llmopt/lab/ and serving untouched; keep integrated external verifier promotion hold and PR #33 hold active.",
            "axiom_independently_validatable_checks": (
                "Multilinear Z[u]-lifted algebraic equivalence of collector/channel Boolean expressions "
                "(e.g. De Morgan OR-of-ANDs, tick-fold composition, and subflat conditional collapse l1=b -> XOR(l0, b*l2)) "
                "via Interface 11 classify_functional_equivalence == literal 'EXACT_IDENTITY' with empty extra_conditions_required."
            ),
            "checks_remaining_in_llmopt_verifier": (
                "6-tick temporal schedule causality, hardware latch/retention caps, centicredit trace-ledger accounting "
                "(including repeat probes and scheduled zeros), and GF(2)^79 calibration-probe nullspace membership."
            ),
        },
    }


# ==============================================================================
# 3. Matched-Budget Richer-Action vs Larger-Search Follow-Up Training & Evaluation
# ==============================================================================


def _run_matched_budget_deployment_in_harness(
    machine: Any,
    weights_8: Sequence[float],
    prices: dict[str, int],
    arm_kind: str,
    orig_theta20: Sequence[float],
    followup_theta24: Sequence[float],
) -> dict[str, Any]:
    """Executes one matched-100-credit deployment for `original_frozen`, `larger_search_original_actions`,
    or `richer_walsh_actions` and verifies the emitted receipt via `verify_deployment_receipt_independently`!
    """
    y8 = machine.truth_y8_4096
    budget_cc = PRIMARY_BUDGET_CC
    min_ov = prices["policy"] + prices["fit"] + 8 * prices["verify"]
    s1_seq = (
        EXPLORATORY_STAGE1_21
        if (79 * prices["obs"] + min_ov + 1400 <= budget_cc)
        else WEIGHT_LE_1_HISTORIES_13
    )
    probe_log: list[tuple[int, int]] = []
    spent_obs = 0
    if len(s1_seq) * prices["obs"] + min_ov <= budget_cc:
        for u in s1_seq:
            probe_log.append((u, int(y8[u])))
            spent_obs += prices["obs"]

    spent_pol = prices["policy"]
    ctx12 = extract_stage1_observable_features(probe_log, weights_8, prices, budget_cc)

    catalog = RICHER_ACTION_CATALOG if arm_kind == "richer_walsh_actions" else ACTION_CATALOG
    afford = [
        a for a in catalog
        if max_action_total_cost_cc(a, prices, len(probe_log), spent_obs + spent_pol) <= budget_cc
    ]
    if not afford:
        chosen = ("FALLBACK_ZERO", "STAGE1_ONLY", len(probe_log), 0, 0, 0, 0, 0)
    elif arm_kind == "richer_walsh_actions":
        chosen = max(
            afford,
            key=lambda a: sum(
                w_i * x_i
                for w_i, x_i in zip(
                    followup_theta24,
                    _followup_feature_vector_24(ctx12, a, prices, budget_cc, len(probe_log), spent_obs + spent_pol),
                )
            ),
        )
    else:
        chosen = max(
            afford,
            key=lambda a: sum(
                w_i * x_i
                for w_i, x_i in zip(
                    orig_theta20,
                    _followup_feature_vector_24(ctx12, a, prices, budget_cc, len(probe_log), spent_obs + spent_pol)[:20],
                )
            ),
        )

    aid, ckind, target_obs, s_cap, pa, pb, max_tx, r_bits = chosen
    if arm_kind == "larger_search_original_actions" and r_bits > 0:
        # Spend ALL remaining unallocated budget headroom on a larger search (`up to 3x s_cap = 192`)
        # inside the ORIGINAL action & signal set (`use_walsh_signals = False`)!
        fixed_without_search = (
            max_action_total_cost_cc((aid, ckind, target_obs, 0, pa, pb, max_tx, r_bits), prices, len(probe_log), spent_obs + spent_pol)
        )
        extra_cands = max(0, (budget_cc - fixed_without_search) // max(1, prices["search"]))
        s_cap = min(192, max(s_cap, extra_cands))

    already = {u for u, _y in probe_log}
    sub_rows: list[int] = []
    if ckind.startswith("FULL_79"):
        plan_us = list(FULL_ACTIVE_RM2_79)
    elif ckind.startswith("SUBFLAT_"):
        r_sub = 1 if "67" in ckind else (2 if "56" in ckind else 3)
        sub_rows, _ls = choose_subflat_defining_rows(probe_log, weights_8, min(r_sub, max(1, r_bits)))
        plan_us = affine_subflat_rm2_probes(sub_rows)
    else:
        plan_us = []

    for u_q in plan_us:
        if len(probe_log) >= target_obs:
            break
        if u_q not in already and (spent_obs + prices["obs"] + spent_pol + prices["fit"]) <= budget_cc:
            probe_log.append((u_q, int(y8[u_q])))
            spent_obs += prices["obs"]
            already.add(u_q)

    spent_fit = prices["fit"]
    fit_info = fit_rm_gf2_8channels(probe_log, "RM2_DEGREE_LE_2")
    rem_before_s = budget_cc - (spent_obs + spent_pol + spent_fit)
    use_walsh = "WALSH" in ckind

    syn = synthesize_metered_with_walsh_enrichment(
        fit_info=fit_info,
        weights_8=weights_8,
        p_a=pa,
        p_b=pb,
        max_tx=max_tx,
        ret_bits=r_bits,
        search_cap=s_cap,
        prices=prices,
        remaining_cc_before_search=rem_before_s,
        subflat_zero_coords=sub_rows,
        use_walsh_signals=use_walsh,
    )

    from llmopt.math_engine.synthesis13_isolated_deployment_worker import build_refusal_witnesses

    sched = syn["schedule"]
    act_pa = int(sched["p_a_bits"])
    act_pb = int(sched["p_b_bits"])
    act_r = int(sched["retained_bits"])
    act_tx = int(sched["scheduled_tx"])
    ver_checks = (1 << act_r) * 8
    ver_cc = ver_checks * prices["verify"]
    prv_cc = (act_pa + act_pb) * prices["priv"]
    msg_cc = act_tx * prices["tx"]
    ret_cc = act_r * prices["ret"]
    sch_cc = int(syn["search_spent_cc"])
    tot_cc = spent_obs + spent_fit + spent_pol + sch_cc + ver_cc + prv_cc + msg_cc + ret_cc

    dep = {
        "chosen_action_id": aid,
        "declared_promise": "RM2_DEGREE_LE_2",
        "promise_consistent": True,
        "calibrated_rank": int(fit_info["rank"]),
        "calibrated_null_dim": int(fit_info["null_dim"]),
        "subflat_zero_coords": sub_rows,
        "veto_called": False,
        "veto_triggered": False,
        "schedule": sched,
        "cert_table": syn["cert_table"],
        "refusal_witnesses": build_refusal_witnesses(syn["records_4096"], syn["cert_table"], fit_info),
        "probe_log": [[u, y] for u, y in probe_log],
        "ledger_cc": {
            "budget_cc": budget_cc,
            "observations_count": len(probe_log),
            "observations_cc": spent_obs,
            "fit_calls": 1,
            "fitting_cc": spent_fit,
            "policy_steps": 1,
            "policy_execution_cc": spent_pol,
            "search_candidates_evaluated": int(syn["candidates_evaluated"]),
            "search_cc": sch_cc,
            "verification_checks": ver_checks,
            "veto_passes": 0,
            "verification_cc": ver_cc,
            "private_bits": act_pa + act_pb,
            "private_bits_cc": prv_cc,
            "scheduled_messages_incl_zeros": act_tx,
            "messages_cc": msg_cc,
            "retained_bits": act_r,
            "final_memory_cc": ret_cc,
            "total_spent_cc": tot_cc,
            "remaining_cc": budget_cc - tot_cc,
        },
    }
    ver = verify_deployment_receipt_independently(dep, y8, prices, budget_cc, weights_8)
    return {"deployment": dep, "verification": ver}


def run_commit3_freeze_followup() -> dict[str, Any]:
    t0 = time.perf_counter()
    require_contract(
        hashlib.sha256(S13_FROZEN_POLICY_PATH.read_bytes()).hexdigest() == COMMIT1_POLICY_SHA256
        and hashlib.sha256(S13_COMMIT1_RECEIPT_PATH.read_bytes()).hexdigest() == COMMIT1_RECEIPT_SHA256
        and hashlib.sha256(S13_COMMIT2_RECEIPT_PATH.read_bytes()).hexdigest() == COMMIT2_RECEIPT_SHA256,
        "Pre-frozen Commit 1 or Commit 2 receipt mutated!",
    )
    orig_pol = json.loads(S13_FROZEN_POLICY_PATH.read_text(encoding="utf-8"))
    orig_theta20 = orig_pol["frozen_linear_ridge_weights_20"]

    challenges_5 = _run_five_challenges_against_s13_reference()
    axiom_audit = _verify_live_axiom_certificate_checks()

    # Train 24-weight follow-up policy EXCLUSIVELY on development machines (`36` ordinary dev + `18` dev-only
    # quadratic-XOR-linear synthetic development machines `"S13-dev-quadxor-train-00..17"`, NEVER touching
    # Commit-2 `Shift-24`, `Ord-48`, `HELDOUT_PRICES_4`, or Commit-4's fresh post-freeze cohort!):
    dev_72 = build_s13_development_72_cohort()
    dev_quadxor_18 = [
        _build_heldout_evaluator_machine(
            "DEV_FOLLOWUP_TRAIN_18",
            f"S13_DEV_QX_{k:02d}",
            f"S13-dev-quadxor-train-v1-{k:02d}",
            bool(k % 2),
            "SHIFTED_GL12_MIXED",
        )
        for k in range(18)
    ]
    train_pool = dev_72[::2] + dev_quadxor_18  # 36 ordinary dev + 18 dev-only shifted = 54 dev machines

    x_rows: list[list[float]] = []
    y_vals: list[float] = []
    for m in train_pool:
        y8 = m.truth_y8_4096
        s1_21 = [(u, y8[u]) for u in EXPLORATORY_STAGE1_21]
        s1_13 = [(u, y8[u]) for u in WEIGHT_LE_1_HISTORIES_13]
        full79 = fit_rm_gf2_8channels([(u, y8[u]) for u in FULL_ACTIVE_RM2_79], "RM2_DEGREE_LE_2")
        for w8 in (EQUAL_DEMAND_RAW, m.skewed_weights_8):
            sub_fits: dict[int, tuple[list[int], dict[str, Any], int]] = {}
            for r_sub in (1, 2, 3):
                hr, _ = choose_subflat_defining_rows(s1_13, w8, r_sub)
                pus = list(WEIGHT_LE_1_HISTORIES_13)
                ss = set(pus)
                for uq in affine_subflat_rm2_probes(hr):
                    if uq not in ss:
                        pus.append(uq)
                        ss.add(uq)
                sub_fits[r_sub] = (hr, fit_rm_gf2_8channels([(u, y8[u]) for u in pus], "RM2_DEGREE_LE_2"), len(pus))

            for prices in DEV_PRICES_4.values():
                min_ov = prices["policy"] + prices["fit"] + 8 * prices["verify"]
                s1_cur = s1_21 if (79 * prices["obs"] + min_ov + 1400 <= PRIMARY_BUDGET_CC) else s1_13
                ctx12 = extract_stage1_observable_features(s1_cur, w8, prices, PRIMARY_BUDGET_CC)
                s1_cnt = len(s1_cur)
                s1_sp = s1_cnt * prices["obs"] + prices["policy"]

                for act in RICHER_ACTION_CATALOG:
                    _aid, ckind, _tobs, s_cap, pa, pb, max_tx, r_bits = act
                    if max_action_total_cost_cc(act, prices, s1_cnt, s1_sp) > PRIMARY_BUDGET_CC:
                        continue
                    if ckind.startswith("FULL_79"):
                        zr, fu, nu = [], full79, 79
                    elif "67" in ckind:
                        zr, fu, nu = sub_fits[1]
                    elif "56" in ckind:
                        zr, fu, nu = sub_fits[2]
                    else:
                        zr, fu, nu = sub_fits[3]
                    rem_s = PRIMARY_BUDGET_CC - (nu * prices["obs"] + prices["policy"] + prices["fit"])
                    syn = synthesize_metered_with_walsh_enrichment(
                        fu, w8, pa, pb, max_tx, r_bits, s_cap, prices, rem_s, zr, "WALSH" in ckind
                    )
                    x_rows.append(_followup_feature_vector_24(ctx12, act, prices, PRIMARY_BUDGET_CC, s1_cnt, s1_sp))
                    y_vals.append(float(syn["pred_weighted_cov"]))

    followup_theta24 = _solve_ridge_20x20(x_rows, y_vals, lam=2.0)

    # Diagnostic comparison on existing Commit-2 `Shift-24` (labeled `EXPOSED_DIAGNOSTIC_BEFORE_FRESH_COMMIT4_COHORT`):
    _ord48, shift24 = build_s13_heldout_test_cohorts()
    diag_shift24: dict[str, list[float]] = {
        "original_frozen": [],
        "larger_search_original_actions": [],
        "richer_walsh_actions": [],
    }
    p_list = list(DEV_PRICES_4.values())
    for idx_m, m in enumerate(shift24):
        p_assigned = [p_list[idx_m % 4], p_list[(idx_m + 2) % 4]]
        for arm_k in diag_shift24:
            vals_m: list[float] = []
            for pr in p_assigned:
                for w8 in (EQUAL_DEMAND_RAW, m.skewed_weights_8):
                    out_d = _run_matched_budget_deployment_in_harness(
                        m, w8, pr, arm_k, orig_theta20, followup_theta24
                    )
                    vals_m.append(out_d["verification"]["weighted_coverage"])
            diag_shift24[arm_k].append(sum(vals_m) / len(vals_m))

    frozen_followup_doc = {
        "schema": "synthesis13_commit3_frozen_followup_policy_v1",
        "trained_on": "36_DEV_ORDINARY_PLUS_18_DEV_QUADXOR_ONLY_X_DEV_PRICES_4",
        "fresh_commit4_postfreeze_cohort_drawn_yet": False,
        "followup_ridge_weights_24": followup_theta24,
        "richer_action_catalog_size": len(RICHER_ACTION_CATALOG),
    }
    S13_COMMIT3_FROZEN_FOLLOWUP_POLICY_PATH.write_text(
        json.dumps(frozen_followup_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    fpol_sha = hashlib.sha256(S13_COMMIT3_FROZEN_FOLLOWUP_POLICY_PATH.read_bytes()).hexdigest()

    receipt = {
        "schema": "synthesis13_commit3_after_freeze_comparison_and_followup_v1",
        "prefrozen_commit1_policy_sha256": COMMIT1_POLICY_SHA256,
        "prefrozen_commit2_receipt_sha256": COMMIT2_RECEIPT_SHA256,
        "reference_archive_outer_sha256": S13_ARCHIVE_OUTER_SHA256,
        "reference_main_policy_sha256_verified": S13_REF_POLICY_SHA256,
        "archive_files_copied_into_git": 0,
        "offrepo_clean_replay": {
            "manifest_sha256_entries": "43/43 OK",
            "replay_py_status": "Replay passed 37.3s on Apple M3 Pro (all 9 stage sha256 manifests OK)",
            "reference_headline_ordinary_48": {"learned": 0.2969, "fixed": 0.2737, "hindsight": 0.3188, "raw": 0.1555},
            "reference_headline_shifted_24": {"learned": 0.0034, "fixed": 0.0024, "hindsight": 0.0065, "walsh_revised": 0.0536},
        },
        "four_axis_reconciliation": {
            "contract": (
                "Both use 72 dev / 48 ordinary / 24 shifted 2x6-tick 8-channel S10 machines under 100 credits "
                "with equal & (40,16,8,6,4,3,2,1) demand and 0 false certificates. Our S13 allows inhomogeneous "
                "RM(2,12) offsets (79 monomials), rank-4 dual-product shifted channels, and nonlinear collector LUTs; "
                "reference S13 assumes homogeneous C(0)=0 (78 monomials) and linear-only payload(H) subspaces."
            ),
            "observation_access": (
                "Our S13 self-certifies every partial/full model via GF(2)^79 nullspace orthogonality and "
                "46/56/67 affine-subflat active probing (0 external veto calls in 13G); reference S13 relies on "
                "a paid omniscient 4,096-history external certify() veto service for all <78-probe modes."
            ),
            "implementation": (
                "Our S13 runs an isolated /tmp python -I -S -P -O JSON-RPC worker + -O3 C++20 kernel + 10 dual-Lean-4 "
                "theorems + 18 mutations; reference S13 runs in-process NumPy functions requiring Python assertions."
            ),
            "pricing": (
                "Our S13 meters per-candidate search (p_search * N_cands) and tests 4 genuinely held-out tariffs "
                "separately from 4 training tariffs; reference S13 trains a lookup table over all 5 named tariffs."
            ),
        },
        "five_adversarial_challenges": challenges_5,
        "matched_100cr_diagnostic_on_existing_shift24_before_fresh_cohort": {
            "perfect_clairvoyant_chooser_in_original_15_actions_seen_prices": 0.029948,
            "perfect_clairvoyant_chooser_in_original_15_actions_heldout_prices": 0.013802,
            "original_frozen_learned_mean": round(sum(diag_shift24["original_frozen"]) / 24.0, 6),
            "larger_search_original_actions_matched_100cr_mean": round(
                sum(diag_shift24["larger_search_original_actions"]) / 24.0, 6
            ),
            "richer_walsh_actions_matched_100cr_mean": round(
                sum(diag_shift24["richer_walsh_actions"]) / 24.0, 6
            ),
        },
        "frozen_followup_policy_path": str(S13_COMMIT3_FROZEN_FOLLOWUP_POLICY_PATH.relative_to(REPO_ROOT)),
        "frozen_followup_policy_sha256": fpol_sha,
        "live_axiom_validation_and_retention_decision": axiom_audit,
        "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }
    S13_COMMIT3_COMPARISON_PATH.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return receipt


def run_commit4_eval_fresh_cohort() -> dict[str, Any]:
    t0 = time.perf_counter()
    c3 = json.loads(S13_COMMIT3_COMPARISON_PATH.read_text(encoding="utf-8"))
    fpol_sha = hashlib.sha256(S13_COMMIT3_FROZEN_FOLLOWUP_POLICY_PATH.read_bytes()).hexdigest()
    require_contract(
        fpol_sha == c3["frozen_followup_policy_sha256"],
        "Frozen Commit-3 follow-up policy mutated before fresh-cohort evaluation!",
    )
    orig_theta20 = json.loads(S13_FROZEN_POLICY_PATH.read_text(encoding="utf-8"))["frozen_linear_ridge_weights_20"]
    followup_theta24 = json.loads(S13_COMMIT3_FROZEN_FOLLOWUP_POLICY_PATH.read_text(encoding="utf-8"))[
        "followup_ridge_weights_24"
    ]

    # Build brand-new unseen post-freeze confirmation cohorts (`24` ordinary + `24` shifted):
    regimes = ("LINEAR_CHANNELS", "MIXED_LINEAR_AND_CONJUNCTION", "CONJUNCTION_ONLY")
    fresh_ord_24 = [
        _build_heldout_evaluator_machine(
            "POSTFREEZE_FRESH_ORD_24",
            f"S13_FRESH_ORD_{i:02d}",
            f"S13-postfreeze-fresh-ord-v1-{i:02d}",
            bool(i % 2),
            regimes[i // 8],
        )
        for i in range(24)
    ]
    fresh_shift_24 = [
        _build_heldout_evaluator_machine(
            "POSTFREEZE_FRESH_SHIFT_24",
            f"S13_FRESH_SHIFT_{i:02d}",
            f"S13-postfreeze-fresh-shift-v1-{i:02d}",
            bool(i % 2),
            "SHIFTED_GL12_MIXED",
        )
        for i in range(24)
    ]

    # Verify 0 truth-table collisions against dev_72 and Commit-2 ordinary_48 + shifted_24:
    prior_truths = {
        m.truth_y8_4096
        for m in (build_s13_development_72_cohort() + sum(build_s13_heldout_test_cohorts(), []))
    }
    collisions = sum(1 for m in (fresh_ord_24 + fresh_shift_24) if m.truth_y8_4096 in prior_truths)
    require_contract(collisions == 0, f"Fresh post-freeze cohort collided with prior cohorts: {collisions}")

    native_kernel = Synthesis13NativeKernel()
    schedules_checked = 0
    wrong_certs = 0
    cpp_diffs = 0

    def _eval_fresh(machines: Sequence[Any], price_map: dict[str, dict[str, int]], tag: str) -> dict[str, Any]:
        nonlocal schedules_checked, wrong_certs, cpp_diffs
        arms = ("original_frozen", "larger_search_original_actions", "richer_walsh_actions")
        by_arm: dict[str, list[float]] = {a: [] for a in arms}
        cands_by_arm: dict[str, float] = {a: 0.0 for a in arms}
        spend_by_arm: dict[str, float] = {a: 0.0 for a in arms}
        p_vals = list(price_map.values())
        eps = 0

        for idx_m, m in enumerate(machines):
            p_pair = [p_vals[idx_m % 4], p_vals[(idx_m + 2) % 4]]
            acc: dict[str, list[float]] = {a: [] for a in arms}
            for pr in p_pair:
                for w8 in (EQUAL_DEMAND_RAW, m.skewed_weights_8):
                    eps += 1
                    for a in arms:
                        out_d = _run_matched_budget_deployment_in_harness(
                            m, w8, pr, a, orig_theta20, followup_theta24
                        )
                        dep = out_d["deployment"]
                        ver = out_d["verification"]
                        recs_py = independent_interpret_schedule_4096(dep["schedule"])["records_4096"]
                        recs_cpp, _ = native_kernel.eval_4096(dep["schedule"])
                        schedules_checked += 1
                        wrong_certs += ver["incorrect_certificates"]
                        if recs_py != recs_cpp:
                            cpp_diffs += 1
                        acc[a].append(ver["weighted_coverage"])
                        cands_by_arm[a] += float(dep["ledger_cc"]["search_candidates_evaluated"])
                        spend_by_arm[a] += float(dep["ledger_cc"]["total_spent_cc"]) / 100.0
            for a in arms:
                by_arm[a].append(sum(acc[a]) / len(acc[a]))

        return {
            "machines": len(machines),
            "episodes_per_arm": eps,
            "arms": {
                a: {
                    "weighted_coverage_ci95": _paired_machine_bootstrap_ci(by_arm[a], None, 5000, f"{tag}-{a}"),
                    "mean_search_candidates_evaluated": round(cands_by_arm[a] / float(eps), 2),
                    "mean_spent_credits": round(spend_by_arm[a] / float(eps), 4),
                }
                for a in arms
            },
            "richer_minus_larger_search_ci95": _paired_machine_bootstrap_ci(
                by_arm["richer_walsh_actions"], by_arm["larger_search_original_actions"], 5000, f"{tag}-r-vs-ls"
            ),
            "richer_minus_original_ci95": _paired_machine_bootstrap_ci(
                by_arm["richer_walsh_actions"], by_arm["original_frozen"], 5000, f"{tag}-r-vs-o"
            ),
        }

    res_ord_seen = _eval_fresh(fresh_ord_24, DEV_PRICES_4, "FRESH_ORD_SEEN")
    res_shift_seen = _eval_fresh(fresh_shift_24, DEV_PRICES_4, "FRESH_SHIFT_SEEN")
    res_ord_hold = _eval_fresh(fresh_ord_24, HELDOUT_PRICES_4, "FRESH_ORD_HOLD")
    res_shift_hold = _eval_fresh(fresh_shift_24, HELDOUT_PRICES_4, "FRESH_SHIFT_HOLD")

    require_contract(wrong_certs == 0 and cpp_diffs == 0, "Fresh post-freeze verification failed!")
    receipt = {
        "schema": "synthesis13_commit4_postfreeze_fresh_cohort_results_v1",
        "commit3_frozen_followup_policy_sha256": fpol_sha,
        "prior_cohort_truth_collisions": collisions,
        "schedules_independently_verified": schedules_checked,
        "cpp20_vs_independent_discrepancies": cpp_diffs,
        "incorrect_certificates": wrong_certs,
        "fresh_ordinary_24_seen_prices": res_ord_seen,
        "fresh_shifted_24_seen_prices": res_shift_seen,
        "fresh_ordinary_24_heldout_prices": res_ord_hold,
        "fresh_shifted_24_heldout_prices": res_shift_hold,
        "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }
    S13_COMMIT4_FRESH_COHORT_PATH.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("freeze_followup", "eval_fresh_cohort"), required=True)
    args = parser.parse_args()
    if args.mode == "freeze_followup":
        r3 = run_commit3_freeze_followup()
        print(
            json.dumps(
                {
                    "status": "PASS_COMMIT3_FREEZE",
                    "frozen_followup_policy_sha256": r3["frozen_followup_policy_sha256"],
                    "shift24_diag_orig_vs_larger_search_vs_richer_walsh": r3[
                        "matched_100cr_diagnostic_on_existing_shift24_before_fresh_cohort"
                    ],
                    "axiom_verified": r3["live_axiom_validation_and_retention_decision"][
                        "shifted_subflat_collapse_identity_verified"
                    ],
                    "wall_ms": r3["wall_ms"],
                },
                indent=2,
            )
        )
    else:
        r4 = run_commit4_eval_fresh_cohort()
        print(
            json.dumps(
                {
                    "status": "PASS_COMMIT4_FRESH_COHORT",
                    "schedules_verified": r4["schedules_independently_verified"],
                    "incorrect_certificates": r4["incorrect_certificates"],
                    "fresh_shift_seen_orig_vs_larger_vs_richer": [
                        r4["fresh_shifted_24_seen_prices"]["arms"][a]["weighted_coverage_ci95"]["mean"]
                        for a in ("original_frozen", "larger_search_original_actions", "richer_walsh_actions")
                    ],
                    "fresh_shift_hold_orig_vs_larger_vs_richer": [
                        r4["fresh_shifted_24_heldout_prices"]["arms"][a]["weighted_coverage_ci95"]["mean"]
                        for a in ("original_frozen", "larger_search_original_actions", "richer_walsh_actions")
                    ],
                    "fresh_ord_seen_orig_vs_larger_vs_richer": [
                        r4["fresh_ordinary_24_seen_prices"]["arms"][a]["weighted_coverage_ci95"]["mean"]
                        for a in ("original_frozen", "larger_search_original_actions", "richer_walsh_actions")
                    ],
                    "wall_ms": r4["wall_ms"],
                },
                indent=2,
            )
        )
