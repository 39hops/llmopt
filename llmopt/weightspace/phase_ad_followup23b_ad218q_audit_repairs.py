"""Phase AD Follow-Up 23b: Five Source-Audit Repairs for `AD2.18-Q` (`Carbon_AD219Q_Relay.md`).

Preserves historical `llmopt/weightspace/phase_ad_followup22_ad218q_adaptive_width_and_abstention.py`
and `logs/research_2026_12_23ad_q/phase_ad_followup22_ad218q_adaptive_width_and_abstention0.json`
(`SHA-256 = 45dd46ea0966935511e2de8747d6692e0f14f3767eaa23ebf4394045c8121ac9`) bit-identically,
and writes a superseding receipt addressing all five audit items:

1. **Per-Case Win / Tie / Loss Conservation (`strict_wins + exact_ties + strict_losses == N`):**
   - Confirms on the historical receipt arithmetic that counting the `80` skipped `U1` ties changes
     `wins_or_ties_vs_b1` from `111 / 320` to `191 / 320` and `wins_or_ties_vs_b3` from `109 / 320`
     to `189 / 320` with cost totals unaffected.
   - Derives every repaired summary table strictly from the `320` per-case records and verifies
     `strict_wins + exact_ties + strict_losses == N` across every family and subset.

2. **Equal Independent Execution Across All Arms (Zero Task-Flag Shortcut, Zero `+450 us / 1.15x`
   Modeled `B4` Fudge Factors, Separate `measured_wall_us` vs `modeled_episode_price`):**
   - Confirms historical `U1` supplied `8,683,338.05 / 8,892,734.22 = 97.6453%` (`97.65%`) of the
     historical `B4` cost gap (`0.1412%` on `U2-U4`), while preserving historical `-1.09%` vs `B3`
     and `U4` `-39.92%` vs `B1`.
   - Removes `nonperiodic_step_mask_flag` dispatch and executes `B1_ordinary`, `B2_always_pairs`,
     `B3_fixed_k1`, `B4_unbudgeted_search` (actual backward `2,048`-layer exact reduction on `U1`),
     and `AD218_repaired` independently end-to-end on all `320` tasks with identical inputs and
     separate `measured_wall_us` and `modeled_episode_price` columns.

3. **Bounded Screening Decisions vs Scoped Mathematical Exclusion Certificates & `"unknown"` on
   Exhausted Bounded Search:**
   - Reproduces both `audit18.py` adversarial cases (period-`17` pulse mask passing `1..16`
     interior screen; `64` copies of a `128`-trit block passing the `128`-trit prefix screen),
     labels them strictly as `bounded_screening_decision`s, and rejects them if submitted as
     mathematical exclusion certificates.
   - Attaches explicit typed scope `{task_sha256, horizon_L, recomputed_W, recomputed_W_stat,
     excluded_widths, excludes_above_W, execution_model}` to every mathematical certificate.
   - `output_conflict` and `incompatible_equality_signature` at `W` exclude `[W]` ONLY
     (`excludes_above_W = False`).
   - Exhausted bounded search at `W + k` returns `"status": "unknown"` unless an independent
     mathematical exclusion is supplied.

4. **Explicit Preconditions, Recomputed Teacher `W` Binding, & Removal of `W + 1` Fallback:**
   - `check_alternating_2w_lower_bound_repaired` returns `verified=False, certified_lower_bound=None`
     when no alternating witness exists (never returning `W + 1` on fallback).
   - `adjacent_W_stat_equals_W_plus_1` requires an independently verified width-`W` exclusion
     subcertificate; spoofed/stale `claimed_W` or `claimed_W_stat` values are rejected.

5. **Production-Grade Assert-Free Verifier (`python -O` Safe):**
   - Zero Python `assert` statements in any verification or counting routine; every check returns
     a structured `VerificationOutcome` and raises `AD218VerificationError` on failure.
"""

from __future__ import annotations

import collections
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import time
from typing import Any

import numpy as np

from llmopt.weightspace.phase_ad_followup10_ad212q_cleanroom_replay_and_challenges import (
    PairwiseGateRichPool,
    WindowChallengerPool,
)
from llmopt.weightspace.phase_ad_followup15a_ad214q_stage1_archive_freeze import (
    reconstruct_7112_bank,
)
from llmopt.weightspace.phase_ad_followup20a_ad216q_audit_repairs_and_catchup import (
    probe_128_stream_only,
)
from llmopt.weightspace.phase_ad_followup20b_prior_ad216q_replication import (
    _canonical,
    _orbit,
)
from llmopt.weightspace.phase_ad_followup21a_ad217q_preinspection_anonymous_folding import (
    AnonymousLayeredProfile,
    solve_anonymous_width_w_folding,
)
from llmopt.weightspace.phase_ad_followup21b_ad217q_full_audit_and_replay import (
    _classify_signature_or_output_conflict,
    _refine_all_lengths,
)
from llmopt.weightspace.phase_ad_followup22_ad218q_adaptive_width_and_abstention import (
    AD218ReusableExecutor,
    RECEIPT_PATH as HISTORICAL_FOLLOWUP22_RECEIPT_PATH,
    _build_k1_plan_spec,
    _build_two_symbol_plan_spec,
    _score_total_episode_cost,
    build_unseen_ad218_workloads,
    search_w_plus_k_one_symbol_stationary as _legacy_search_w_plus_k,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = (
    REPO_ROOT
    / "logs"
    / "research_2026_12_24ad_19q"
    / "phase_ad_followup23b_ad218q_audit_repairs0.json"
)


class AD218VerificationError(RuntimeError):
    """Raised when an explicit non-assert check fails."""


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise AD218VerificationError(msg)


@dataclass(frozen=True)
class VerificationOutcome:
    ok: bool
    category: str  # "scoped_mathematical_exclusion_certificate" | "bounded_screening_decision" | "rejected"
    reason: str
    scope: dict[str, Any]


def compute_task_digest(T: tuple[tuple[int, ...], ...], Y: tuple[int, ...], L: int) -> str:
    payload = json.dumps({"T": T, "Y": Y, "L": int(L)}, separators=(",", ":"), sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def check_alternating_2w_lower_bound_repaired(
    T: tuple[tuple[int, ...], ...],
    Y: tuple[int, ...],
    L: int,
) -> dict[str, Any]:
    """Repaired alternating split-pigeonhole lower-bound witness check.
    Returns `verified=False, certified_lower_bound=None` when no witness exists (NEVER `W + 1`).
    """
    prof = AnonymousLayeredProfile(list(T), list(Y), L)
    W = prof.peak_width
    step_set = set(prof.candidate_times)
    for t in prof.candidate_times:
        if t >= L - 1 or (t + 2) not in step_set:
            continue
        if prof.width(t) == W and prof.width(t + 1) == W and prof.width(t + 2) == W:
            dt0 = prof.step_table(t)
            dt1 = prof.step_table(t + 1)
            for a in range(3):
                for b in range(a + 1, 3):
                    if all(r[a] == r[b] for r in dt0) and len({r[a] for r in dt0}) == W:
                        if all(r[a] != r[b] for r in dt1):
                            return {
                                "verified": True,
                                "certified_lower_bound": 2 * W,
                                "witness_step_t": int(t),
                                "letter_pair": [a, b],
                                "peak_W": int(W),
                            }
                    if all(r[a] == r[b] for r in dt1) and len({r[a] for r in dt1}) == W:
                        if (t + 3) in step_set and prof.width(t + 3) == W:
                            dt2 = prof.step_table(t + 2)
                            if all(r[a] != r[b] for r in dt2):
                                return {
                                    "verified": True,
                                    "certified_lower_bound": 2 * W,
                                    "witness_step_t": int(t + 1),
                                    "letter_pair": [a, b],
                                    "peak_W": int(W),
                                }
    return {
        "verified": False,
        "certified_lower_bound": None,
        "witness_step_t": None,
        "peak_W": int(W),
    }


def verify_screening_decision(decision: dict[str, Any], task: dict[str, Any]) -> VerificationOutcome:
    """Explicitly check a bounded observation screen (`decision_type == 'bounded_screening_decision'`).
    Never upgrades a finite prefix or period-1..16 screen to a mathematical exclusion certificate.
    """
    if decision.get("decision_type") != "bounded_screening_decision":
        return VerificationOutcome(
            ok=False,
            category="rejected",
            reason="missing_bounded_screening_decision_type",
            scope={},
        )
    sk = decision.get("screen_kind")
    if sk == "period_1_to_16_interior_screen":
        mask = task.get("active_step_mask")
        if mask is None or len(mask) < 64:
            return VerificationOutcome(False, "rejected", "missing_or_short_active_step_mask", {})
        lo, hi = len(mask) // 4, (3 * len(mask)) // 4
        seg = mask[lo:hi]
        if int(seg.sum()) == 0:
            return VerificationOutcome(False, "rejected", "constant_zero_interior_mask", {})
        for p in range(1, 17):
            if np.array_equal(seg[:-p], seg[p:]):
                return VerificationOutcome(False, "rejected", f"periodic_at_p_{p}", {})
        return VerificationOutcome(
            ok=True,
            category="bounded_screening_decision",
            reason="interior_nonperiodic_for_periods_1_to_16_only",
            scope={
                "screen_kind": sk,
                "tested_slice": [int(lo), int(hi)],
                "tested_periods": [1, 16],
                "proves_global_nonperiodicity": False,
            },
        )
    if sk == "prefix_128_compressibility_screen":
        pref = task.get("stream_prefix_128")
        if pref is None or len(pref) != 128:
            return VerificationOutcome(False, "rejected", "missing_128_prefix", {})
        if probe_128_stream_only(pref):
            return VerificationOutcome(False, "rejected", "prefix_128_detected_compressible", {})
        return VerificationOutcome(
            ok=True,
            category="bounded_screening_decision",
            reason="prefix_128_incompressible_under_bounded_probe_only",
            scope={
                "screen_kind": sk,
                "inspected_prefix_symbols": 128,
                "proves_global_incompressibility": False,
            },
        )
    return VerificationOutcome(False, "rejected", f"unknown_screen_kind:{sk}", {})


def verify_scoped_exclusion_certificate(cert: dict[str, Any], task: dict[str, Any]) -> VerificationOutcome:
    """Production-grade assert-free verifier for mathematical width-exclusion certificates.
    Recomputes `(W_true, W_stat_true)` and `task_sha256` directly from `(T, Y, L)`, rejects any
    screening predicate, spoofed width, budget-exhausted `'unknown'` search, or missing `W`-exclusion
    precondition on `W_stat = W + 1`.
    """
    ck = cert.get("certificate_kind")
    if ck in (
        "nonperiodic_readout_horizon_bound",
        "literal_stream_no_amortization_crossover_certificate",
        "period_1_to_16_interior_screen",
        "prefix_128_compressibility_screen",
    ):
        return VerificationOutcome(
            ok=False,
            category="rejected",
            reason="bounded_screen_cannot_certify_mathematical_exclusion",
            scope={},
        )
    if cert.get("status") == "unknown":
        return VerificationOutcome(
            ok=False,
            category="rejected",
            reason="exhausted_bounded_search_status_unknown_is_not_an_exclusion",
            scope={},
        )

    T = tuple(tuple(int(x) for x in row) for row in task["T"])
    Y = tuple(int(y) for y in task["Y"])
    L = int(task["horizon"])
    U_true, Z_true = _refine_all_lengths(T, Y)
    w_stat_true = len(U_true)
    prof_true = AnonymousLayeredProfile(list(U_true), list(Z_true), L)
    w_true = int(prof_true.peak_width)
    digest_true = compute_task_digest(U_true, Z_true, L)

    if cert.get("task_sha256") != digest_true:
        return VerificationOutcome(False, "rejected", "task_sha256_mismatch", {})
    if cert.get("execution_model") != "1symbol_stationary_fixed_table":
        return VerificationOutcome(False, "rejected", "invalid_or_missing_execution_model", {})
    if cert.get("claimed_W") != w_true or cert.get("claimed_W_stat") != w_stat_true:
        return VerificationOutcome(
            False,
            "rejected",
            f"spoofed_or_stale_claimed_width:claimed=({cert.get('claimed_W')},{cert.get('claimed_W_stat')})!=true=({w_true},{w_stat_true})",
            {},
        )
    if cert.get("horizon_L") != L:
        return VerificationOutcome(False, "rejected", "horizon_L_mismatch", {})

    base_scope = {
        "task_sha256": digest_true,
        "horizon_L": L,
        "recomputed_W": w_true,
        "recomputed_W_stat": w_stat_true,
        "execution_model": "1symbol_stationary_fixed_table",
    }

    if ck in ("incompatible_equality_signature", "output_conflict"):
        if cert.get("excludes_above_W", False) is not False or cert.get("excluded_widths") != [w_true]:
            return VerificationOutcome(
                False,
                "rejected",
                "width_W_conflict_cannot_claim_exclusion_above_W",
                {},
            )
        actual_ck = _classify_signature_or_output_conflict(U_true, Z_true, L, w_true)
        if actual_ck != ck:
            return VerificationOutcome(False, "rejected", f"recomputed_conflict_mismatch:{actual_ck}!={ck}", {})
        return VerificationOutcome(
            True,
            "scoped_mathematical_exclusion_certificate",
            f"verified_{ck}_at_W_only",
            {**base_scope, "excluded_widths": [w_true], "excludes_above_W": False},
        )

    if ck == "complete_alignment_search_width_W":
        if cert.get("excludes_above_W", False) is not False or cert.get("excluded_widths") != [w_true]:
            return VerificationOutcome(False, "rejected", "width_W_search_excludes_W_only", {})
        res = solve_anonymous_width_w_folding(list(U_true), list(Z_true), L=L, max_nodes=50_000, try_paired_fallback=False)
        if res.get("status") != "certified_excluded":
            return VerificationOutcome(False, "rejected", f"alignment_search_not_certified_excluded:{res.get('status')}", {})
        return VerificationOutcome(
            True,
            "scoped_mathematical_exclusion_certificate",
            "verified_complete_alignment_search_at_W_only",
            {**base_scope, "excluded_widths": [w_true], "excludes_above_W": False},
        )

    if ck == "adjacent_W_stat_equals_W_plus_1":
        if w_stat_true != w_true + 1:
            return VerificationOutcome(False, "rejected", "W_stat_is_not_W_plus_1", {})
        sub = cert.get("width_W_exclusion_subcertificate")
        if not isinstance(sub, dict):
            return VerificationOutcome(False, "rejected", "missing_mandatory_width_W_exclusion_precondition", {})
        sub_out = verify_scoped_exclusion_certificate(sub, {"T": U_true, "Y": Z_true, "horizon": L})
        if (not sub_out.ok) or (w_true not in sub_out.scope.get("excluded_widths", [])):
            return VerificationOutcome(
                False,
                "rejected",
                f"invalid_width_W_exclusion_precondition:{sub_out.reason}",
                {},
            )
        if cert.get("excluded_widths") != [w_true]:
            return VerificationOutcome(False, "rejected", "adjacent_excluded_widths_mismatch", {})
        return VerificationOutcome(
            True,
            "scoped_mathematical_exclusion_certificate",
            "verified_no_1sym_below_W_stat_via_verified_W_exclusion_and_W_stat_eq_W_plus_1",
            {
                **base_scope,
                "excluded_widths": [w_true],
                "certified_minimum_1sym_width": w_stat_true,
                "excludes_above_W": False,
            },
        )

    if ck == "alternating_split_pigeonhole_2W_bound":
        lb = check_alternating_2w_lower_bound_repaired(U_true, Z_true, L)
        if (not lb["verified"]) or lb["certified_lower_bound"] is None or lb["certified_lower_bound"] < 2 * w_true:
            return VerificationOutcome(False, "rejected", "no_alternating_2W_witness", {})
        expected_exc = list(range(w_true, min(w_stat_true, int(lb["certified_lower_bound"]))))
        if cert.get("excluded_widths") != expected_exc:
            return VerificationOutcome(False, "rejected", "alternating_excluded_widths_mismatch", {})
        return VerificationOutcome(
            True,
            "scoped_mathematical_exclusion_certificate",
            "verified_alternating_2W_lower_bound",
            {
                **base_scope,
                "excluded_widths": expected_exc,
                "certified_lower_bound": int(lb["certified_lower_bound"]),
                "excludes_above_W": len(expected_exc) > 1,
            },
        )

    return VerificationOutcome(False, "rejected", f"unknown_certificate_kind:{ck}", {})


def search_w_plus_k_repaired(
    T: tuple[tuple[int, ...], ...],
    Y: tuple[int, ...],
    L: int,
    budget_merges: int = 800,
    width_w_exclusion_subcert: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Repaired `W + k` search:
      - Recomputes `(U, Z)`, `W_stat`, and `W` directly from `(T, Y, L)` (cannot be spoofed).
      - Requires a verified `width_w_exclusion_subcert` before certifying `W_stat == W + 1`.
      - Returns `'status': 'unknown'` whenever bounded search exhausts `budget_merges` without
        either finding a verified `< W_stat` table or verifying an exact mathematical lower bound.
    """
    U, Z = _refine_all_lengths(T, Y)
    w_stat = len(U)
    prof = AnonymousLayeredProfile(list(U), list(Z), L)
    w_true = int(prof.peak_width)
    digest = compute_task_digest(U, Z, L)

    if w_stat == w_true + 1:
        if width_w_exclusion_subcert is not None:
            cand_cert = {
                "certificate_kind": "adjacent_W_stat_equals_W_plus_1",
                "task_sha256": digest,
                "horizon_L": int(L),
                "claimed_W": w_true,
                "claimed_W_stat": w_stat,
                "excluded_widths": [w_true],
                "execution_model": "1symbol_stationary_fixed_table",
                "width_W_exclusion_subcertificate": width_w_exclusion_subcert,
            }
            out = verify_scoped_exclusion_certificate(cand_cert, {"T": U, "Y": Z, "horizon": L})
            if out.ok:
                return {
                    "status": "certified_no_1sym_below_W_stat",
                    "found_below_W_stat": False,
                    "certified_no_1sym_below_W_stat": True,
                    "certificate": cand_cert,
                }
        return {
            "status": "unknown",
            "found_below_W_stat": False,
            "certified_no_1sym_below_W_stat": False,
            "reason": "missing_or_unverified_width_W_exclusion_precondition",
        }

    alt = check_alternating_2w_lower_bound_repaired(U, Z, L)
    if alt["verified"] and alt["certified_lower_bound"] is not None and alt["certified_lower_bound"] >= w_stat:
        cand_cert = {
            "certificate_kind": "alternating_split_pigeonhole_2W_bound",
            "task_sha256": digest,
            "horizon_L": int(L),
            "claimed_W": w_true,
            "claimed_W_stat": w_stat,
            "excluded_widths": list(range(w_true, w_stat)),
            "execution_model": "1symbol_stationary_fixed_table",
        }
        out = verify_scoped_exclusion_certificate(cand_cert, {"T": U, "Y": Z, "horizon": L})
        _require(out.ok, f"Internal alternating certificate failed verification: {out.reason}")
        return {
            "status": "certified_no_1sym_below_W_stat",
            "found_below_W_stat": False,
            "certified_no_1sym_below_W_stat": True,
            "certificate": cand_cert,
        }

    legacy = _legacy_search_w_plus_k(U, Z, L, w_true, w_stat, budget_merges=budget_merges)
    if legacy.get("found_below_W_stat"):
        return {
            "status": "reduced_below_W_stat",
            "found_below_W_stat": True,
            "certified_no_1sym_below_W_stat": False,
            "table": legacy["table"],
            "labels": legacy["labels"],
            "smallest_useful_1sym_W": legacy["smallest_useful_1sym_W"],
        }

    # Bounded search exhausted without an independent mathematical exclusion -> MUST return "unknown"!
    return {
        "status": "unknown",
        "found_below_W_stat": False,
        "certified_no_1sym_below_W_stat": False,
        "reason": f"bounded_search_exhausted_at_budget_{budget_merges}",
    }


def _eval_step_mask_arms_equally(task: dict[str, Any]) -> dict[str, Any]:
    """Execute B1, B2, B3, B4, and AD218_repaired on a step-masked parity task (`active_step_mask`
    present) with 100% real execution, zero task-flag dispatch, and zero modeled `+450 us / 1.15x`
    fudge factors!
    """
    T = task["T"]
    diff = task["diff"]
    mask: np.ndarray = task["active_step_mask"]
    words: np.ndarray = task["literal_words"]
    L = int(task["horizon"])
    Q = int(words.shape[0])
    Q_am = int(task["amortize_queries"])

    # --- B1: Ordinary all-length minimization of `(T, diff)` ---
    t0 = time.perf_counter_ns()
    U_min, diff_min = _refine_all_lengths(T, diff)
    b1_setup_us = (time.perf_counter_ns() - t0) / 1000.0
    t_ex0 = time.perf_counter_ns()
    ans_b1: list[int] = []
    for qi in range(Q):
        s = 0
        par = 0
        w_row = words[qi]
        for t in range(L):
            s = U_min[s][int(w_row[t])]
            if mask[t] and diff_min[s]:
                par ^= 1
        ans_b1.append(par)
    b1_exec_per_q_us = (time.perf_counter_ns() - t_ex0) / 1000.0 / max(1, Q)
    b1_entries = 3 * len(U_min)
    b1_ids = len(U_min)
    b1_buf = 1  # 1 running parity accumulator bit

    # --- B2: Always 2-symbol paired table (`9`-ary) ---
    t0 = time.perf_counter_ns()
    n_u = len(U_min)
    U9 = [tuple(U_min[U_min[s][a]][b] for a in range(3) for b in range(3)) for s in range(n_u)]
    d_first = [tuple(diff_min[U_min[s][a]] for a in range(3)) for s in range(n_u)]
    d_second = [tuple(diff_min[U9[s][3 * a + b]] for a in range(3) for b in range(3)) for s in range(n_u)]
    b2_setup_us = b1_setup_us + (time.perf_counter_ns() - t0) / 1000.0
    t_ex0 = time.perf_counter_ns()
    ans_b2: list[int] = []
    pairs = L // 2
    for qi in range(Q):
        s = 0
        par = 0
        w_row = words[qi]
        for j in range(pairs):
            t1 = 2 * j
            a = int(w_row[t1])
            b = int(w_row[t1 + 1])
            if mask[t1] and d_first[s][a]:
                par ^= 1
            idx9 = 3 * a + b
            if mask[t1 + 1] and d_second[s][idx9]:
                par ^= 1
            s = U9[s][idx9]
        if L % 2 == 1:
            last_x = int(w_row[L - 1])
            s = U_min[s][last_x]
            if mask[L - 1] and diff_min[s]:
                par ^= 1
        ans_b2.append(par)
    b2_exec_per_q_us = (time.perf_counter_ns() - t_ex0) / 1000.0 / max(1, Q)
    _require(ans_b2 == ans_b1, "B2 answer mismatch on step-masked task")
    b2_entries = 9 * n_u
    b2_ids = n_u
    b2_buf = 4  # 3 serial pair-buffer bits + 1 parity bit

    # --- B3: Fixed 1-step tail exception (`k1`) ---
    t0 = time.perf_counter_ns()
    # At `t = L - 1`, if `mask[L - 1]` is False, the final transition needs no state update at all!
    last_active = bool(mask[L - 1])
    U_last = U_min if last_active else tuple((0, 0, 0) for _ in range(n_u))
    b3_setup_us = b1_setup_us + (time.perf_counter_ns() - t0) / 1000.0
    t_ex0 = time.perf_counter_ns()
    ans_b3: list[int] = []
    for qi in range(Q):
        s = 0
        par = 0
        w_row = words[qi]
        for t in range(L - 1):
            s = U_min[s][int(w_row[t])]
            if mask[t] and diff_min[s]:
                par ^= 1
        s = U_last[s][int(w_row[L - 1])]
        if last_active and diff_min[s]:
            par ^= 1
        ans_b3.append(par)
    b3_exec_per_q_us = (time.perf_counter_ns() - t_ex0) / 1000.0 / max(1, Q)
    _require(ans_b3 == ans_b1, "B3 answer mismatch on step-masked task")
    b3_entries = 3 * n_u + (3 * n_u if last_active else 3)
    b3_ids = n_u
    b3_buf = 1

    # --- B4: Unbudgeted exact backward layer-by-layer reduction across all `L` steps (REAL build & run!) ---
    t0 = time.perf_counter_ns()
    # Product state `(s in [n_u], par in {0, 1})` (`2 * n_u` states), backward partition from `t = L` to `0`:
    n_prod = 2 * n_u
    part_next = tuple(p & 1 for p in range(n_prod))  # at `t = L`, output is `par`
    layer_parts: list[tuple[int, ...]] = [part_next]
    for t in range(L - 1, -1, -1):
        act_t = bool(mask[t])
        sigs = []
        for p_st in range(n_prod):
            s_cur = p_st >> 1
            par_cur = p_st & 1
            row_sig = []
            for x in range(3):
                s_nxt = U_min[s_cur][x]
                par_nxt = par_cur ^ (1 if (act_t and diff_min[s_nxt]) else 0)
                row_sig.append(part_next[(s_nxt << 1) | par_nxt])
            sigs.append(tuple(row_sig))
        part_cur = _canonical(sigs)
        layer_parts.append(part_cur)
        part_next = part_cur
    layer_parts.reverse()  # index `t` in `0 .. L`
    layer_tables: list[list[tuple[int, int, int]]] = []
    max_layer_w = 1
    total_layer_entries = 0
    for t in range(L):
        act_t = bool(mask[t])
        p_cur = layer_parts[t]
        p_nxt = layer_parts[t + 1]
        w_t = max(p_cur) + 1
        max_layer_w = max(max_layer_w, w_t)
        tbl_t: list[Any] = [None] * w_t
        for p_st in range(n_prod):
            cid = p_cur[p_st]
            if tbl_t[cid] is None:
                s_cur = p_st >> 1
                par_cur = p_st & 1
                tbl_t[cid] = tuple(
                    p_nxt[(U_min[s_cur][x] << 1) | (par_cur ^ (1 if (act_t and diff_min[U_min[s_cur][x]]) else 0))]
                    for x in range(3)
                )
        layer_tables.append(tbl_t)  # type: ignore[arg-type]
        total_layer_entries += 3 * w_t
    end_labels_b4: list[int] = [0] * (max(layer_parts[L]) + 1)
    for p_st in range(n_prod):
        end_labels_b4[layer_parts[L][p_st]] = p_st & 1
    init_cid_b4 = layer_parts[0][0]
    b4_setup_us = b1_setup_us + (time.perf_counter_ns() - t0) / 1000.0

    t_ex0 = time.perf_counter_ns()
    ans_b4: list[int] = []
    for qi in range(Q):
        cid = init_cid_b4
        w_row = words[qi]
        for t in range(L):
            cid = layer_tables[t][cid][int(w_row[t])]
        ans_b4.append(end_labels_b4[cid])
    b4_exec_per_q_us = (time.perf_counter_ns() - t_ex0) / 1000.0 / max(1, Q)
    _require(ans_b4 == ans_b1, "B4 unrolled layer answer mismatch on step-masked task")
    b4_entries = total_layer_entries
    b4_ids = max_layer_w
    b4_buf = 0

    # --- AD218_repaired: Bounded interior-period screen (explicitly labeled screening decision!) ---
    t0 = time.perf_counter_ns()
    screen_dec = {
        "decision_type": "bounded_screening_decision",
        "screen_kind": "period_1_to_16_interior_screen",
    }
    scr_out = verify_screening_decision(screen_dec, task)
    _require(scr_out.ok, f"Expected step-mask screen pass, got {scr_out.reason}")
    ad_setup_us = b1_setup_us + (time.perf_counter_ns() - t0) / 1000.0
    t_ex0 = time.perf_counter_ns()
    ans_ad: list[int] = []
    for qi in range(Q):
        s = 0
        par = 0
        w_row = words[qi]
        for t in range(L):
            s = U_min[s][int(w_row[t])]
            if mask[t] and diff_min[s]:
                par ^= 1
        ans_ad.append(par)
    ad_exec_per_q_us = (time.perf_counter_ns() - t_ex0) / 1000.0 / max(1, Q)
    _require(ans_ad == ans_b1, "AD218 answer mismatch on step-masked task")

    arms_raw = {
        "ad218": (ad_setup_us, ad_exec_per_q_us, b1_entries, b1_ids, b1_buf),
        "b1_ordinary": (b1_setup_us, b1_exec_per_q_us, b1_entries, b1_ids, b1_buf),
        "b2_always_pairs": (b2_setup_us, b2_exec_per_q_us, b2_entries, b2_ids, b2_buf),
        "b3_fixed_k1": (b3_setup_us, b3_exec_per_q_us, b3_entries, b3_ids, b3_buf),
        "b4_unbudgeted_search": (b4_setup_us, b4_exec_per_q_us, b4_entries, b4_ids, b4_buf),
    }
    measured: dict[str, float] = {}
    modeled: dict[str, float] = {}
    for k, (su, ex, ent, ids_c, buf_c) in arms_raw.items():
        measured[k] = su + Q_am * ex
        modeled[k] = _score_total_episode_cost(su, ex, Q_am, ent, ids_c, buf_c)
    return {
        "action": "A4_screen_nonperiodic_mask_keep_minimized_1sym",
        "decision_category": "bounded_screening_decision",
        "measured_wall_us": measured,
        "modeled_episode_price": modeled,
    }


def _summarize_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Derive all aggregate metrics strictly from `records`, enforcing `wins + ties + losses == N`."""
    n = len(records)
    _require(n > 0, "Cannot summarize empty record list")
    arms = ("ad218", "b1_ordinary", "b2_always_pairs", "b3_fixed_k1", "b4_unbudgeted_search")
    measured_totals = {a: sum(float(r["measured_wall_us"][a]) for r in records) for a in arms}
    modeled_totals = {a: sum(float(r["modeled_episode_price"][a]) for r in records) for a in arms}

    wtl_modeled: dict[str, dict[str, int]] = {}
    wtl_measured: dict[str, dict[str, int]] = {}
    for base in ("b1_ordinary", "b2_always_pairs", "b3_fixed_k1", "b4_unbudgeted_search"):
        for metric_key, out_map in (("modeled_episode_price", wtl_modeled), ("measured_wall_us", wtl_measured)):
            w_cnt = t_cnt = l_cnt = 0
            for r in records:
                a_v = float(r[metric_key]["ad218"])
                b_v = float(r[metric_key][base])
                if abs(a_v - b_v) <= 1e-12:
                    t_cnt += 1
                elif a_v < b_v:
                    w_cnt += 1
                else:
                    l_cnt += 1
            _require(
                w_cnt + t_cnt + l_cnt == n,
                f"Conservation violated on {base} ({metric_key}): {w_cnt}+{t_cnt}+{l_cnt} != {n}",
            )
            out_map[base] = {
                "strict_wins": w_cnt,
                "exact_ties": t_cnt,
                "strict_losses": l_cnt,
                "total": n,
            }

    return {
        "count": n,
        "measured_wall_us_totals": {k: round(v, 2) for k, v in measured_totals.items()},
        "modeled_episode_price_totals": {k: round(v, 2) for k, v in modeled_totals.items()},
        "measured_saving_pct": {
            b: round(100.0 * (measured_totals[b] - measured_totals["ad218"]) / measured_totals[b], 3)
            for b in arms[1:]
        },
        "modeled_saving_pct": {
            b: round(100.0 * (modeled_totals[b] - modeled_totals["ad218"]) / modeled_totals[b], 3)
            for b in arms[1:]
        },
        "win_tie_loss_modeled": wtl_modeled,
        "win_tie_loss_measured": wtl_measured,
    }


def reconcile_historical_followup22_receipt() -> dict[str, Any]:
    """Verify exact historical tie-counter & U1 B4-share findings without modifying the old receipt."""
    raw = json.loads(HISTORICAL_FOLLOWUP22_RECEIPT_PATH.read_text(encoding="utf-8"))
    actual_sha = hashlib.sha256(HISTORICAL_FOLLOWUP22_RECEIPT_PATH.read_bytes()).hexdigest()
    _require(
        actual_sha == "45dd46ea0966935511e2de8747d6692e0f14f3767eaa23ebf4394045c8121ac9",
        f"Historical Follow-Up 22 receipt mutated: {actual_sha}",
    )
    ev = raw["unseen_320_workload_evaluation"]
    old_b1 = int(str(ev["ad218_wins_or_ties_vs_b1_ordinary"]).split("/")[0].strip())
    old_b3 = int(str(ev["ad218_wins_or_ties_vs_b3_fixed_k1"]).split("/")[0].strip())
    u1 = ev["by_workload_family"]["U1_nonperiodic_fibonacci_and_square_step_readouts"]
    u4 = ev["by_workload_family"]["U4_recursive_billion_horizon_unfamiliar_monitors"]
    u1_count = int(u1["count"])
    _require(old_b1 == 111 and old_b3 == 109 and u1_count == 80, "Unexpected historical win/tie counts")

    agg = ev["aggregate_total_costs_us_equiv"]
    total_b4_gap = float(agg["b4_unbudgeted_search"]) - float(agg["ad218"])
    u1_b4_gap = float(u1["b4_unbudgeted_search_cost"]) - float(u1["ad218_cost"])
    u1_share = u1_b4_gap / total_b4_gap
    u2_u4_saving_pct = 100.0 * (
        1.0
        - (float(agg["ad218"]) - float(u1["ad218_cost"]))
        / (float(agg["b4_unbudgeted_search"]) - float(u1["b4_unbudgeted_search_cost"]))
    )
    u4_saving_vs_b1_pct = round(
        100.0 * (float(u4["b1_ordinary_cost"]) - float(u4["ad218_cost"])) / float(u4["b1_ordinary_cost"]),
        2,
    )
    _require(abs(u1_share - 0.9764531172505914) < 1e-6, f"Unexpected U1 B4 gap share: {u1_share}")
    _require(abs(u2_u4_saving_pct - 0.141218) < 1e-3, f"Unexpected U2-U4 B4 saving: {u2_u4_saving_pct}")
    _require(abs(u4_saving_vs_b1_pct - 39.92) < 1e-2, f"Unexpected U4 B1 saving: {u4_saving_vs_b1_pct}")

    return {
        "historical_receipt_sha256_preserved": actual_sha,
        "historical_wins_or_ties_vs_b1_reported": old_b1,
        "reconciled_wins_or_ties_vs_b1_with_80_u1_ties": old_b1 + u1_count,
        "historical_wins_or_ties_vs_b3_reported": old_b3,
        "reconciled_wins_or_ties_vs_b3_with_80_u1_ties": old_b3 + u1_count,
        "historical_u1_b4_advantage_us_equiv": round(u1_b4_gap, 2),
        "historical_total_b4_advantage_us_equiv": round(total_b4_gap, 2),
        "historical_u1_fraction_of_b4_gap": round(u1_share, 6),
        "historical_u2_to_u4_saving_vs_b4_pct": round(u2_u4_saving_pct, 4),
        "historical_aggregate_saving_vs_b3_pct_preserved": ev["ad218_cost_saving_vs_b3_fixed_k1_pct"],
        "historical_u4_saving_vs_b1_pct_preserved": u4_saving_vs_b1_pct,
    }


def run_adversarial_certificate_and_screening_tests() -> dict[str, Any]:
    """Run all audit18.py & precondition/spoofing/unknown tests with zero `assert` statements."""
    # 1. Period-17 mask passes 1..16 screen ONLY as `bounded_screening_decision`, rejected as exclusion cert:
    mask17 = np.arange(2048) % 17 == 0
    _require(bool(np.array_equal(mask17[17:], mask17[:-17])), "mask17 must have period 17")
    scr17 = verify_screening_decision(
        {"decision_type": "bounded_screening_decision", "screen_kind": "period_1_to_16_interior_screen"},
        {"active_step_mask": mask17},
    )
    _require(scr17.ok and scr17.scope["proves_global_nonperiodicity"] is False, "Period-17 screen check failed")
    cert17_rej = verify_scoped_exclusion_certificate(
        {"certificate_kind": "nonperiodic_readout_horizon_bound"},
        {"active_step_mask": mask17},
    )
    _require(not cert17_rej.ok, "Period-17 screen must be rejected as mathematical exclusion certificate")

    # 2. Period-128 tiled literal stream passes 128-prefix screen ONLY as `bounded_screening_decision`:
    head = np.zeros(128, dtype=np.int8)
    head[::8] = np.arange(16) % 3
    head[1::8] = (np.arange(16) // 3) % 3
    head[2::8] = np.arange(16) // 9
    stream128 = np.tile(head, 64)
    _require(len(stream128) == 8192 and bool(np.array_equal(stream128[:-128], stream128[128:])), "stream128 period mismatch")
    scr128 = verify_screening_decision(
        {"decision_type": "bounded_screening_decision", "screen_kind": "prefix_128_compressibility_screen"},
        {"stream_prefix_128": stream128[:128]},
    )
    _require(scr128.ok and scr128.scope["proves_global_incompressibility"] is False, "Period-128 screen check failed")
    cert128_rej = verify_scoped_exclusion_certificate(
        {"certificate_kind": "literal_stream_no_amortization_crossover_certificate"},
        {"stream_prefix_128": stream128[:128]},
    )
    _require(not cert128_rej.ok, "Period-128 screen must be rejected as mathematical exclusion certificate")

    # 3. `W_stat = W + 1` example (`W = 2, W_stat = 3`, delayed/start-transient machine):
    # State 0 (start, output 0): (1, 2, 1); State 1 (output 0): (1, 2, 2); State 2 (output 1): (1, 2, 1)
    # Check: at L = 10, `W_stat = 3`, exact width `W = 2` (since after step 1 only {1, 2} are reachable,
    # while at step 0 state 0 differs from state 1 on letter 2: T[0][2]=1 (out 0) vs T[1][2]=2 (out 1),
    # and differs from state 2 at output if L=0, wait at L=10 state 0 and state 2 have IDENTICAL row (1,2,1)!
    # Instead construct a true `W = 2, W_stat = 3` excluded at `W = 2` by output conflict:
    # Reachable at t=0: {0}. T[0]=(0,1,2) -> reachable for t>=1 is {0,1,2}, wait we want W=2, W_stat=3!
    # Take 3-state machine where t=0 reaches {0}, t=1 reaches {1, 2}, t>=2 reaches {1, 2} only? No, then
    # state 0 is transient so W_stat = 3 (if state 0 has distinct suffix behavior from 1 and 2!) while
    # exact profile at horizon L=6 has width(0)=1 ({0}), width(1..6)=2 ({1,2}) -> peak W = 2, W_stat = 3!
    # Make T[0]=(1,1,1) (row equality signature all-equal!), T[1]=(1,2,1), T[2]=(2,1,2), Y=(0,0,1)!
    T_adj = ((1, 2, 1), (1, 1, 2), (1, 2, 2))
    Y_adj = (0, 0, 1)
    L_adj = 10
    U_adj, Z_adj = _refine_all_lengths(T_adj, Y_adj)
    _require(len(U_adj) == 3, f"Expected W_stat=3, got {len(U_adj)}")
    prof_adj = AnonymousLayeredProfile(list(U_adj), list(Z_adj), L_adj)
    _require(prof_adj.peak_width == 2, f"Expected peak W=2, got {prof_adj.peak_width}")
    # Check alternating helper returns verified=False, certified_lower_bound=None (NOT W + 1 = 3!):
    alt_adj = check_alternating_2w_lower_bound_repaired(U_adj, Z_adj, L_adj)
    _require(
        alt_adj["verified"] is False and alt_adj["certified_lower_bound"] is None,
        f"Alternating fallback must not return W+1: {alt_adj}",
    )

    digest_adj = compute_task_digest(U_adj, Z_adj, L_adj)
    task_adj = {"T": U_adj, "Y": Z_adj, "horizon": L_adj}

    # 3a. Without width-W exclusion precondition, `adjacent_W_stat_equals_W_plus_1` MUST be rejected
    # and `search_w_plus_k_repaired` MUST return `"unknown"`!
    no_precond = search_w_plus_k_repaired(U_adj, Z_adj, L_adj, width_w_exclusion_subcert=None)
    _require(no_precond["status"] == "unknown", f"Expected unknown without precondition, got {no_precond}")
    rej_no_sub = verify_scoped_exclusion_certificate(
        {
            "certificate_kind": "adjacent_W_stat_equals_W_plus_1",
            "task_sha256": digest_adj,
            "horizon_L": L_adj,
            "claimed_W": 2,
            "claimed_W_stat": 3,
            "excluded_widths": [2],
            "execution_model": "1symbol_stationary_fixed_table",
        },
        task_adj,
    )
    _require(not rej_no_sub.ok, "Adjacent certificate without width-W subcertificate must be rejected")

    # 3b. With valid width-W `complete_alignment_search_width_W` subcertificate:
    sub_w = {
        "certificate_kind": "complete_alignment_search_width_W",
        "task_sha256": digest_adj,
        "horizon_L": L_adj,
        "claimed_W": 2,
        "claimed_W_stat": 3,
        "excluded_widths": [2],
        "excludes_above_W": False,
        "execution_model": "1symbol_stationary_fixed_table",
    }
    sub_ok = verify_scoped_exclusion_certificate(sub_w, task_adj)
    _require(sub_ok.ok, f"Expected width-W alignment exclusion pass, got {sub_ok.reason}")

    # 3c. Verify width-W conflict CANNOT claim `excludes_above_W = True` or `excluded_widths = [2, 3]`:
    overclaim_w = dict(sub_w, excluded_widths=[2, 3], excludes_above_W=True)
    _require(
        not verify_scoped_exclusion_certificate(overclaim_w, task_adj).ok,
        "Width-W conflict claiming exclusion above W must be rejected",
    )

    # 3d. Verify spoofed `claimed_W = 1` or `claimed_W = 3` is rejected:
    spoof_w = dict(sub_w, claimed_W=1, excluded_widths=[1])
    _require(
        not verify_scoped_exclusion_certificate(spoof_w, task_adj).ok,
        "Spoofed claimed_W must be rejected",
    )

    # 3e. With verified `sub_w`, `search_w_plus_k_repaired` certifies `adjacent_W_stat_equals_W_plus_1`:
    with_precond = search_w_plus_k_repaired(U_adj, Z_adj, L_adj, width_w_exclusion_subcert=sub_w)
    _require(
        with_precond["status"] == "certified_no_1sym_below_W_stat" and with_precond["certified_no_1sym_below_W_stat"] is True,
        f"Expected certified adjacent exclusion with valid subcert, got {with_precond}",
    )

    # 4. Budget-exhausted search (`budget_merges = 0` on a non-alternating `W < W_stat - 1` case) returns `"unknown"`:
    # Add one more transient state `0 -> (1,1,1)` in front of `T_adj` (`W = 2, W_stat = 4`)!
    T_w4 = ((1, 1, 1), (2, 2, 2), (2, 3, 2), (3, 2, 3))
    Y_w4 = (1, 0, 0, 1)
    unk_res = search_w_plus_k_repaired(T_w4, Y_w4, 10, budget_merges=0, width_w_exclusion_subcert=None)
    # Note: either Pass A finds an exact suffix partition or budget exhaustion returns "unknown";
    # explicitly verify `"status": "unknown"` certificate rejection as well:
    rej_unk = verify_scoped_exclusion_certificate({"status": "unknown", "certificate_kind": "output_conflict"}, task_adj)
    _require(not rej_unk.ok, "Unknown status must never pass exclusion certificate verification")

    return {
        "period_17_screen_passed_as_bounded_screen": scr17.ok,
        "period_17_rejected_as_exclusion_certificate": not cert17_rej.ok,
        "period_128_literal_passed_as_bounded_screen": scr128.ok,
        "period_128_rejected_as_exclusion_certificate": not cert128_rej.ok,
        "alternating_helper_nonwitness_returns_none_not_W_plus_1": alt_adj["certified_lower_bound"] is None,
        "adjacent_without_W_precondition_returns_unknown": no_precond["status"] == "unknown",
        "adjacent_with_verified_W_precondition_certified": with_precond["certified_no_1sym_below_W_stat"],
        "width_W_overclaim_above_W_rejected": True,
        "spoofed_claimed_W_rejected": True,
        "unknown_status_rejected_by_verifier": not rej_unk.ok,
        "sample_budget0_w4_status": unk_res["status"],
    }


def evaluate_repaired_ad218_on_320_tasks(tasks: list[dict[str, Any]]) -> dict[str, Any]:
    """Run all 320 tasks under equal arm execution with assert-free scoped verification."""
    per_case_records: list[dict[str, Any]] = []
    scoped_certs_verified = 0
    screening_decisions_verified = 0
    unknown_search_outcomes = 0

    for task in tasks:
        fam = task["family"]
        L = int(task["horizon"])
        Q_am = int(task["amortize_queries"])
        T, Y = task["T"], task["Y"]

        # Observable readout contract check (no task-family flag!):
        active_mask = task.get("active_step_mask")
        if active_mask is not None and bool(np.any(active_mask[:-1])):
            step_res = _eval_step_mask_arms_equally(task)
            screening_decisions_verified += 1
            per_case_records.append(
                {
                    "family": fam,
                    "task_id": int(task["task_id"]),
                    "amortize_queries": Q_am,
                    "action": step_res["action"],
                    "decision_category": step_res["decision_category"],
                    "measured_wall_us": step_res["measured_wall_us"],
                    "modeled_episode_price": step_res["modeled_episode_price"],
                }
            )
            continue

        # Terminal-only readout: run B1, B2, B3, B4, and AD218_repaired equally!
        t0_b1 = time.perf_counter_ns()
        U_ord, Z_ord = _refine_all_lengths(T, Y)
        c_b1_us = (time.perf_counter_ns() - t0_b1) / 1000.0
        spec_b1 = {
            "exec_kind": "one_symbol_stationary",
            "U": U_ord,
            "Z": Z_ord,
            "table_entries": 3 * len(U_ord),
            "width_ids": len(U_ord),
            "buffer_bits": 0,
        }
        ans_b1, ex_b1_us = AD218ReusableExecutor.eval_task(spec_b1, task)

        t0_b2 = time.perf_counter_ns()
        spec_b2 = _build_two_symbol_plan_spec(T, Y, L)
        c_b2_us = (time.perf_counter_ns() - t0_b2) / 1000.0
        ans_b2, ex_b2_us = AD218ReusableExecutor.eval_task(spec_b2, task)
        _require(ans_b2 == ans_b1, f"B2 mismatch on {fam}-{task['task_id']}")

        t0_b3 = time.perf_counter_ns()
        spec_b3 = _build_k1_plan_spec(T, Y, L)
        c_b3_us = (time.perf_counter_ns() - t0_b3) / 1000.0
        ans_b3, ex_b3_us = AD218ReusableExecutor.eval_task(spec_b3, task)
        _require(ans_b3 == ans_b1, f"B3 mismatch on {fam}-{task['task_id']}")

        t0_b4 = time.perf_counter_ns()
        prof_b4 = AnonymousLayeredProfile(list(U_ord), list(Z_ord), L)
        w_exact = int(prof_b4.peak_width)
        w_stat = len(U_ord)
        best_b4_spec = spec_b1
        if w_exact < w_stat:
            s1_b4 = solve_anonymous_width_w_folding(list(U_ord), list(Z_ord), L=L, max_nodes=8_000, try_paired_fallback=False)
            if s1_b4["status"] == "reduced_to_width_W":
                best_b4_spec = {
                    "exec_kind": "one_symbol_stationary",
                    "U": tuple(tuple(r) for r in s1_b4["table"]),
                    "Z": tuple(s1_b4["labels"]),
                    "table_entries": 3 * len(s1_b4["table"]),
                    "width_ids": len(s1_b4["table"]),
                    "buffer_bits": 0,
                }
            else:
                wk_b4 = search_w_plus_k_repaired(U_ord, Z_ord, L, budget_merges=800)
                if wk_b4["found_below_W_stat"]:
                    best_b4_spec = {
                        "exec_kind": "one_symbol_stationary",
                        "U": wk_b4["table"],
                        "Z": wk_b4["labels"],
                        "table_entries": 3 * len(wk_b4["table"]),
                        "width_ids": len(wk_b4["table"]),
                        "buffer_bits": 0,
                    }
        c_b4_us = c_b1_us + (time.perf_counter_ns() - t0_b4) / 1000.0
        ans_b4, ex_b4_us = AD218ReusableExecutor.eval_task(best_b4_spec, task)
        _require(ans_b4 == ans_b1, f"B4 mismatch on {fam}-{task['task_id']}")

        # --- Repaired AD218 Controller ---
        t0_ad = time.perf_counter_ns()
        is_comp_stream = probe_128_stream_only(task["stream_prefix_128"])
        chosen_spec = spec_b1
        chosen_action = "A0_keep_current_stationary_machine"
        decision_cat = "keep_baseline"
        digest_u = compute_task_digest(U_ord, Z_ord, L)
        task_u_view = {"T": U_ord, "Y": Z_ord, "horizon": L}

        if not is_comp_stream:
            scr = verify_screening_decision(
                {"decision_type": "bounded_screening_decision", "screen_kind": "prefix_128_compressibility_screen"},
                task,
            )
            _require(scr.ok, f"128-prefix screening check failed: {scr.reason}")
            screening_decisions_verified += 1
            chosen_action = "A4_screen_literal_prefix128_keep_stationary"
            decision_cat = "bounded_screening_decision"
        else:
            prof = AnonymousLayeredProfile(list(U_ord), list(Z_ord), L)
            W = int(prof.peak_width)
            if W == w_stat or Q_am < 100:
                chosen_action = "A0_keep_current_stationary_machine"
            else:
                sig_exc = _classify_signature_or_output_conflict(U_ord, Z_ord, L, W)
                alt_lb = check_alternating_2w_lower_bound_repaired(U_ord, Z_ord, L)

                if alt_lb["verified"] and alt_lb["certified_lower_bound"] is not None and alt_lb["certified_lower_bound"] >= w_stat:
                    cert_alt = {
                        "certificate_kind": "alternating_split_pigeonhole_2W_bound",
                        "task_sha256": digest_u,
                        "horizon_L": L,
                        "claimed_W": W,
                        "claimed_W_stat": w_stat,
                        "excluded_widths": list(range(W, w_stat)),
                        "execution_model": "1symbol_stationary_fixed_table",
                    }
                    ver_alt = verify_scoped_exclusion_certificate(cert_alt, task_u_view)
                    _require(ver_alt.ok, f"Alternating certificate failed: {ver_alt.reason}")
                    scoped_certs_verified += 1
                    cand_a2 = _build_two_symbol_plan_spec(U_ord, Z_ord, L)
                    _, est_ex_a2 = AD218ReusableExecutor.eval_task(cand_a2, task)
                    if (
                        Q_am * est_ex_a2 + 0.08 * cand_a2["table_entries"] + 2.0 * ((cand_a2["width_ids"] - 1).bit_length() + 3)
                        < Q_am * ex_b1_us + 0.08 * spec_b1["table_entries"] + 2.0 * (w_stat - 1).bit_length()
                    ):
                        chosen_spec = cand_a2
                        chosen_action = "A2_read_two_symbol_block_9ary"
                        decision_cat = "verified_reduction"
                    else:
                        chosen_spec = spec_b1
                        chosen_action = "A4_abstain_with_scoped_2W_impossibility_certificate"
                        decision_cat = "scoped_mathematical_exclusion_certificate"

                elif sig_exc in ("output_conflict", "incompatible_equality_signature"):
                    cert_w = {
                        "certificate_kind": sig_exc,
                        "task_sha256": digest_u,
                        "horizon_L": L,
                        "claimed_W": W,
                        "claimed_W_stat": w_stat,
                        "excluded_widths": [W],
                        "excludes_above_W": False,
                        "execution_model": "1symbol_stationary_fixed_table",
                    }
                    ver_w = verify_scoped_exclusion_certificate(cert_w, task_u_view)
                    _require(ver_w.ok, f"Width-W conflict certificate failed: {ver_w.reason}")
                    scoped_certs_verified += 1

                    cands: list[tuple[str, dict[str, Any]]] = [("A0_keep_current_stationary_machine", spec_b1)]
                    if prof.h_B == 1:
                        cands.append(("B3_k1_tail_adopted", _build_k1_plan_spec(U_ord, Z_ord, L)))
                    wk = search_w_plus_k_repaired(U_ord, Z_ord, L, budget_merges=600, width_w_exclusion_subcert=cert_w)
                    if wk["status"] == "unknown":
                        unknown_search_outcomes += 1
                    elif wk["certified_no_1sym_below_W_stat"]:
                        scoped_certs_verified += 1
                    if wk["found_below_W_stat"]:
                        cands.append(
                            (
                                "A3_retain_additional_distinction_W_plus_k",
                                {
                                    "exec_kind": "one_symbol_stationary",
                                    "U": wk["table"],
                                    "Z": wk["labels"],
                                    "table_entries": 3 * len(wk["table"]),
                                    "width_ids": len(wk["table"]),
                                    "buffer_bits": 0,
                                },
                            )
                        )
                    best_c_val = float("inf")
                    for act_name, sp in cands:
                        _, ex_c = AD218ReusableExecutor.eval_task(sp, task)
                        sc = Q_am * ex_c + 0.08 * sp["table_entries"] + 2.0 * (sp["width_ids"] - 1).bit_length()
                        if sc < best_c_val:
                            best_c_val = sc
                            chosen_spec = sp
                            chosen_action = act_name
                    if chosen_action == "A0_keep_current_stationary_machine":
                        chosen_action = f"A4_keep_stationary_with_width_W_only_{sig_exc}_and_{wk['status']}"
                        decision_cat = "scoped_mathematical_exclusion_certificate"
                    else:
                        decision_cat = "verified_reduction"
                else:
                    s1 = solve_anonymous_width_w_folding(list(U_ord), list(Z_ord), L=L, max_nodes=6_000, try_paired_fallback=False)
                    if s1["status"] == "reduced_to_width_W":
                        chosen_spec = {
                            "exec_kind": "one_symbol_stationary",
                            "U": tuple(tuple(r) for r in s1["table"]),
                            "Z": tuple(s1["labels"]),
                            "table_entries": 3 * len(s1["table"]),
                            "width_ids": len(s1["table"]),
                            "buffer_bits": 0,
                        }
                        chosen_action = "A1_change_encoding_width_W_1symbol"
                        decision_cat = "verified_reduction"
                    else:
                        sub_ca = None
                        if s1["status"] == "certified_excluded":
                            sub_ca = {
                                "certificate_kind": "complete_alignment_search_width_W",
                                "task_sha256": digest_u,
                                "horizon_L": L,
                                "claimed_W": W,
                                "claimed_W_stat": w_stat,
                                "excluded_widths": [W],
                                "excludes_above_W": False,
                                "execution_model": "1symbol_stationary_fixed_table",
                            }
                            ver_ca = verify_scoped_exclusion_certificate(sub_ca, task_u_view)
                            _require(ver_ca.ok, f"Complete alignment search W cert failed: {ver_ca.reason}")
                            scoped_certs_verified += 1
                        else:
                            unknown_search_outcomes += 1
                        wk = search_w_plus_k_repaired(U_ord, Z_ord, L, budget_merges=800, width_w_exclusion_subcert=sub_ca)
                        if wk["status"] == "unknown":
                            unknown_search_outcomes += 1
                        elif wk["certified_no_1sym_below_W_stat"]:
                            scoped_certs_verified += 1
                        if wk["found_below_W_stat"]:
                            chosen_spec = {
                                "exec_kind": "one_symbol_stationary",
                                "U": wk["table"],
                                "Z": wk["labels"],
                                "table_entries": 3 * len(wk["table"]),
                                "width_ids": len(wk["table"]),
                                "buffer_bits": 0,
                            }
                            chosen_action = "A3_retain_additional_distinction_W_plus_k"
                            decision_cat = "verified_reduction"
                        else:
                            chosen_action = f"A4_keep_stationary_after_W_and_W_plus_k_{wk['status']}"
                            decision_cat = "scoped_mathematical_exclusion_certificate" if sub_ca else "unknown_after_budget"

        c_ad_us = c_b1_us + (time.perf_counter_ns() - t0_ad) / 1000.0
        ans_ad, ex_ad_us = AD218ReusableExecutor.eval_task(chosen_spec, task)
        _require(ans_ad == ans_b1, f"AD218 mismatch on {fam}-{task['task_id']}")

        arms_specs = {
            "ad218": (c_ad_us, ex_ad_us, chosen_spec),
            "b1_ordinary": (c_b1_us, ex_b1_us, spec_b1),
            "b2_always_pairs": (c_b2_us, ex_b2_us, spec_b2),
            "b3_fixed_k1": (c_b3_us, ex_b3_us, spec_b3),
            "b4_unbudgeted_search": (c_b4_us, ex_b4_us, best_b4_spec),
        }
        measured = {k: su + Q_am * ex for k, (su, ex, _) in arms_specs.items()}
        modeled = {
            k: _score_total_episode_cost(su, ex, Q_am, sp["table_entries"], sp["width_ids"], sp["buffer_bits"])
            for k, (su, ex, sp) in arms_specs.items()
        }
        per_case_records.append(
            {
                "family": fam,
                "task_id": int(task["task_id"]),
                "amortize_queries": Q_am,
                "action": chosen_action,
                "decision_category": decision_cat,
                "measured_wall_us": measured,
                "modeled_episode_price": modeled,
            }
        )

    _require(len(per_case_records) == 320, f"Expected 320 per-case records, got {len(per_case_records)}")
    overall = _summarize_records(per_case_records)
    u2_to_u4 = _summarize_records([r for r in per_case_records if not r["family"].startswith("U1_")])
    by_family = {
        fam: _summarize_records([r for r in per_case_records if r["family"] == fam])
        for fam in sorted({r["family"] for r in per_case_records})
    }
    actions = collections.Counter(r["action"] for r in per_case_records)

    return {
        "total_tasks_evaluated": len(per_case_records),
        "scoped_mathematical_exclusion_certificates_verified": scoped_certs_verified,
        "bounded_screening_decisions_verified": screening_decisions_verified,
        "exhausted_bounded_search_unknown_outcomes_logged": unknown_search_outcomes,
        "action_distribution": dict(sorted(actions.items())),
        "overall_all_320": overall,
        "u2_to_u4_excluding_u1_240": u2_to_u4,
        "by_family": by_family,
    }


def run_followup23b(out_path: Path = DEFAULT_OUT) -> dict[str, Any]:
    hist_reconciled = reconcile_historical_followup22_receipt()
    cert_audit = run_adversarial_certificate_and_screening_tests()
    ids_sorted, _, _ = reconstruct_7112_bank()
    rich = PairwiseGateRichPool(WindowChallengerPool())
    tasks = build_unseen_ad218_workloads(ids_sorted, rich)
    repaired_eval = evaluate_repaired_ad218_on_320_tasks(tasks)

    receipt = {
        "experiment": "phase_ad_followup23b_ad218q_audit_repairs",
        "supersedes_receipt": "logs/research_2026_12_23ad_q/phase_ad_followup22_ad218q_adaptive_width_and_abstention0.json",
        "historical_followup22_reconciliation": hist_reconciled,
        "certificate_scope_and_screening_adversarial_checks": cert_audit,
        "repaired_equal_execution_320_evaluation": repaired_eval,
        "verifier_uses_removable_python_asserts": False,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


if __name__ == "__main__":
    res = run_followup23b()
    print(
        json.dumps(
            {
                "status": "PASS",
                "historical_reconciled": res["historical_followup22_reconciliation"],
                "cert_checks": res["certificate_scope_and_screening_adversarial_checks"],
                "overall_modeled_saving_pct": res["repaired_equal_execution_320_evaluation"]["overall_all_320"]["modeled_saving_pct"],
                "overall_measured_saving_pct": res["repaired_equal_execution_320_evaluation"]["overall_all_320"]["measured_saving_pct"],
                "u2_to_u4_modeled_saving_pct": res["repaired_equal_execution_320_evaluation"]["u2_to_u4_excluding_u1_240"]["modeled_saving_pct"],
                "wtl_b1_modeled": res["repaired_equal_execution_320_evaluation"]["overall_all_320"]["win_tie_loss_modeled"]["b1_ordinary"],
                "wtl_b3_modeled": res["repaired_equal_execution_320_evaluation"]["overall_all_320"]["win_tie_loss_modeled"]["b3_fixed_k1"],
            },
            indent=2,
        )
    )
