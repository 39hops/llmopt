"""Phase Z0: Repair the Y5 Measurement of Success (non-blind historical replay).

Documents and repairs both Y5 measurement defects WITHOUT modifying the frozen
historical receipt `logs/research_2026_12_21y/phase_y5_hidden_feedback_and_mechanism_separation0.json`:
  - Defect A: Y5 requested `["total_walks_len5", "root_returns_len6"]` while supplying
    `root_returns[0..11]` and `total_walks[0..11]` (direct input-to-target overlap).
  - Defect B: `phase_y5_blind_mechanism_proposer.py` used `if grammar_raw else DEFAULT_QUERY_GRAMMAR`,
    converting an explicitly empty menu `query_grammar: []` into the 12-query default menu.

Provides:
  1. Explicit `INPUT_TO_TARGET_DEPENDENCY_TABLE` and fail-closed `validate_no_input_target_overlap`.
  2. Verified missing-menu (`DEFAULT_FROM_MISSING`) vs empty-menu (`DISABLED_EMPTY_MENU`) tests.
  3. Sealed pre-reveal prediction/abstention logging (SHA-256 chained before evaluator reveal).
  4. Independent competing targets (`edge_count`, `sink_count`, `triangle_count_at_root`,
     `in_degree_sorted`) kept strictly separate from `recurrence_extrapolation_control`
     (`root_returns_len15`, `total_walks_len15`).
  5. Three distinct non-conflated success metrics:
     - `true_candidate_retained`
     - `uniquely_identified` (+ `wrong_unique_count`)
     - `independent_target_predictions` (`exact_predicted`, `abstained_competing`, `wrong_predicted`)

All replayed Y5 suites are explicitly labeled `NON_BLIND_HISTORICAL_REPLAY`.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import resource
import subprocess
import sys
import time
from typing import Any

from llmopt.weightspace import phase_y5_hidden_feedback_and_mechanism_separation as _y5
from llmopt.weightspace import phase_z0_repaired_y5_proposer as _z0_helpers

REPO_ROOT = Path(__file__).resolve().parents[2]
HIST_Y5_RECEIPT = REPO_ROOT / "logs" / "research_2026_12_21y" / "phase_y5_hidden_feedback_and_mechanism_separation0.json"
HIST_Y5_PROPOSER = REPO_ROOT / "llmopt" / "weightspace" / "phase_y5_blind_mechanism_proposer.py"
REPAIRED_PROPOSER = REPO_ROOT / "llmopt" / "weightspace" / "phase_z0_repaired_y5_proposer.py"
OUT_PATH = REPO_ROOT / "logs" / "research_2026_12_21z" / "phase_z0_y5_measurement_repair0.json"

_RET_LEN_RE = re.compile(r"^root_returns_len(\d+)$")
_TOT_LEN_RE = re.compile(r"^total_walks_len(\d+)$")

# Explicit declarative input-to-target dependency table.
INPUT_TO_TARGET_DEPENDENCY_TABLE: dict[str, dict[str, str]] = {
    "root_returns": {
        "direct_targets": "root_returns_len{0..len-1}; plus self_loop_count_at_root when len >= 2",
        "recurrence_extrapolated_targets": "root_returns_len{k >= len} when len >= 2 * n_vertices (Cayley-Hamilton)",
    },
    "total_walks": {
        "direct_targets": "total_walks_len{0..len-1}; plus root_out_degree when len >= 2",
        "recurrence_extrapolated_targets": "total_walks_len{k >= len} when len >= 2 * n_vertices (Cayley-Hamilton)",
    },
    "first_return_and_survival": {
        "direct_targets": "root_returns_len{0..max_len}, self_loop_count_at_root (len>=2), root_out_degree (len>=2)",
        "recurrence_extrapolated_targets": "root_returns_len{k > max_len} and total_walks_len{k >= 0} via R=1/(1-F), W=S/(1-F) when complete first-return series observed",
    },
    "generic_readouts.out_degree_sorted": {
        "direct_targets": "out_degree_sorted, edge_count, sink_count, max_nonroot_out_degree",
        "recurrence_extrapolated_targets": "none",
    },
    "generic_readouts.in_degree_sorted": {
        "direct_targets": "in_degree_sorted, edge_count",
        "recurrence_extrapolated_targets": "none",
    },
    "generic_readouts.edge_count": {
        "direct_targets": "edge_count",
        "recurrence_extrapolated_targets": "none",
    },
    "generic_readouts.sink_count": {
        "direct_targets": "sink_count",
        "recurrence_extrapolated_targets": "none",
    },
    "generic_readouts.triangle_count_at_root": {
        "direct_targets": "triangle_count_at_root, root_returns_len3 (when self_loop_count_at_root known and no 2-cycle/self-loop confounding)",
        "recurrence_extrapolated_targets": "none",
    },
    "generic_readouts.<qid>": {
        "direct_targets": "<qid>",
        "recurrence_extrapolated_targets": "none",
    },
}

_DERIVED_FROM_READOUT: dict[str, set[str]] = {
    "out_degree_sorted": {"out_degree_sorted", "edge_count", "sink_count", "max_nonroot_out_degree"},
    "in_degree_sorted": {"in_degree_sorted", "edge_count"},
}


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _peak_rss_bytes() -> int:
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(ru) if sys.platform == "darwin" else int(ru) * 1024


def compute_supplied_and_extrapolated_dependencies(
    observations: dict[str, Any],
    budget: dict[str, Any],
) -> tuple[dict[str, list[str]], set[str], set[str]]:
    """Return (by_source_reason, direct_targets_exact_or_prefix, recurrence_extrap_checks)."""
    direct: dict[str, str] = {}
    n_v = int(budget["n_vertices"])
    ret_obs = observations.get("root_returns")
    tot_obs = observations.get("total_walks")
    fr_obs = observations.get("first_return_and_survival")
    extra_obs = observations.get("generic_readouts") or {}

    direct_set: set[str] = set()
    extrap_set: set[str] = set()
    reasons: dict[str, list[str]] = {}

    def _add_direct(tgt: str, src: str) -> None:
        direct_set.add(tgt)
        reasons.setdefault(tgt, []).append(f"direct:{src}")
        direct[tgt] = src

    if ret_obs is not None:
        h_ret = len(ret_obs)
        for k in range(h_ret):
            _add_direct(f"root_returns_len{k}", f"root_returns[{k}]")
        if h_ret >= 2:
            _add_direct("self_loop_count_at_root", "root_returns[1]")
        if h_ret >= 2 * n_v:
            extrap_set.add("root_returns_extrap")
    if tot_obs is not None:
        h_tot = len(tot_obs)
        for k in range(h_tot):
            _add_direct(f"total_walks_len{k}", f"total_walks[{k}]")
        if h_tot >= 2:
            _add_direct("root_out_degree", "total_walks[1]")
        if h_tot >= 2 * n_v:
            extrap_set.add("total_walks_extrap")
    if fr_obs is not None:
        fr_ret, fr_surv = fr_obs
        m_len = max(len(fr_ret), len(fr_surv)) - 1
        for k in range(m_len + 1):
            _add_direct(f"root_returns_len{k}", f"first_return_and_survival[0..{m_len}]")
        if len(fr_ret) >= 2 and len(fr_surv) >= 2:
            _add_direct("self_loop_count_at_root", "first_return_and_survival[1]")
            _add_direct("root_out_degree", "first_return_and_survival[1]")
        if len(fr_ret) >= n_v + 1:
            extrap_set.add("root_returns_extrap")
            extrap_set.add("total_walks_extrap")
    for qid in extra_obs:
        for t in _DERIVED_FROM_READOUT.get(qid, {qid}):
            _add_direct(t, f"generic_readouts.{qid}")
    return reasons, direct_set, extrap_set


def validate_no_input_target_overlap(
    observations: dict[str, Any],
    budget: dict[str, Any],
    requested_targets: list[str],
    *,
    allow_recurrence_extrapolation: bool = False,
) -> dict[str, Any]:
    """Fail closed if any requested target overlaps supplied inputs (or recurrence extrapolation when disallowed)."""
    reasons, direct_set, extrap_set = compute_supplied_and_extrapolated_dependencies(observations, budget)
    overlaps: list[dict[str, Any]] = []
    extrap_hits: list[dict[str, Any]] = []
    for tgt in requested_targets:
        if tgt in direct_set:
            overlaps.append({"target": tgt, "sources": reasons[tgt], "kind": "DIRECT_INPUT_OVERLAP"})
            continue
        m_ret = _RET_LEN_RE.match(tgt)
        if m_ret and "root_returns_extrap" in extrap_set:
            extrap_hits.append({"target": tgt, "kind": "RECURRENCE_EXTRAPOLATION_FROM_CAYLEY_HAMILTON"})
            if not allow_recurrence_extrapolation:
                overlaps.append({"target": tgt, "sources": ["cayley_hamilton:root_returns"], "kind": "RECURRENCE_EXTRAPOLATION_OVERLAP"})
        m_tot = _TOT_LEN_RE.match(tgt)
        if m_tot and "total_walks_extrap" in extrap_set:
            extrap_hits.append({"target": tgt, "kind": "RECURRENCE_EXTRAPOLATION_FROM_CAYLEY_HAMILTON"})
            if not allow_recurrence_extrapolation:
                overlaps.append({"target": tgt, "sources": ["cayley_hamilton:total_walks"], "kind": "RECURRENCE_EXTRAPOLATION_OVERLAP"})
    if overlaps:
        raise ValueError(f"INPUT_TARGET_OVERLAP: {json.dumps(overlaps, sort_keys=True)}")
    return {
        "valid": True,
        "requested_targets": list(requested_targets),
        "allow_recurrence_extrapolation": allow_recurrence_extrapolation,
        "extrapolation_targets_flagged": extrap_hits,
    }


def _run_proposer(script_path: Path, payload: dict[str, Any], timeout_s: float = 30.0) -> dict[str, Any]:
    t0 = time.perf_counter_ns()
    proc = subprocess.run(
        [sys.executable, "-I", str(script_path)],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        env={"PATH": "/usr/bin:/bin"},
        timeout=timeout_s,
    )
    elapsed_ms = (time.perf_counter_ns() - t0) / 1e6
    if proc.returncode != 0:
        raise RuntimeError(f"Proposer failed (rc={proc.returncode}): {proc.stderr[:600]}")
    out = json.loads(proc.stdout)
    out["_subprocess_ms"] = round(elapsed_ms, 3)
    return out


def _canon(g: list[list[int]]) -> tuple[tuple[int, ...], ...]:
    return _z0_helpers._canonical_rooted_key(g)


def _eval_repaired_rollout(
    g_true: list[list[int]],
    init_obs: dict[str, Any],
    budget: dict[str, Any],
    grammar_spec: list[list[Any]] | None,
    policy_name: str,
    independent_targets: list[str],
    *,
    max_rounds: int = 2,
    seed: str = "phase-z0-rollout",
) -> dict[str, Any]:
    """Run rollout with strict overlap validation, sealed pre-reveal log, and 3 separate metrics."""
    obs = json.loads(json.dumps(init_obs))
    obs.setdefault("generic_readouts", {})
    asked: list[str] = []
    total_cost = 0.0
    cost_map = {q: float(c) for q, c in (grammar_spec if grammar_spec is not None else _z0_helpers.DEFAULT_QUERY_GRAMMAR)}
    pre_reveal_chain: list[dict[str, Any]] = []
    prev_hash = "0" * 64
    last_out: dict[str, Any] = {}
    round0_competing_targets: list[str] = []

    for rnd in range(max_rounds + 1):
        # Enforce zero input-to-target overlap against CURRENT observations (after asked queries!).
        remaining_targets = [
            t
            for t in independent_targets
            if not any(t in _DERIVED_FROM_READOUT.get(q, {q}) for q in obs["generic_readouts"])
        ]
        if remaining_targets:
            validate_no_input_target_overlap(obs, budget, remaining_targets, allow_recurrence_extrapolation=False)
        payload: dict[str, Any] = {
            "observations": obs,
            "budget": budget,
            "already_asked": asked,
            "predict_targets": remaining_targets,
            "seed": f"{seed}-r{rnd}",
        }
        if grammar_spec is not None:
            payload["query_grammar"] = grammar_spec
        last_out = _run_proposer(REPAIRED_PROPOSER, payload)

        preds = last_out["target_predictions_pre_reveal"]
        if rnd == 0:
            round0_competing_targets = [t for t, p in preds.items() if p["n_distinct_values"] >= 2]
        entry = {
            "round": rnd,
            "cum_cost": round(total_cost, 3),
            "menu_resolution": last_out["menu_resolution"],
            "n_candidates": len(last_out["candidates_canonical"]),
            "uniqueness_status": last_out["uniqueness_status"],
            "proposer_pre_reveal_sha256": last_out["pre_reveal_record_sha256"],
            "predictions": preds,
            "prev_chain_sha256": prev_hash,
        }
        prev_hash = hashlib.sha256(json.dumps(entry, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
        entry["chain_sha256"] = prev_hash
        pre_reveal_chain.append(entry)

        cands = last_out["candidates_canonical"]
        if len(cands) <= 1 or last_out["enumeration"]["budget_exhausted"] or rnd == max_rounds:
            break
        if last_out["menu_resolution"] == "DISABLED_EMPTY_MENU":
            break
        sel = last_out["query_selection"]["selected"].get(policy_name)
        if not sel:
            break
        ans = _z0_helpers.eval_generic_query(g_true, sel)
        obs["generic_readouts"][sel] = list(ans) if isinstance(ans, tuple) else ans
        asked.append(sel)
        total_cost += cost_map[sel]

    # REVEAL PHASE: score ONLY against sealed pre_reveal_chain[-1]!
    true_ck = _canon(g_true)
    cand_cks = [_canon(c) for c in last_out["candidates_canonical"]]
    true_retained = true_ck in cand_cks
    uniquely_identified = (not last_out["enumeration"]["budget_exhausted"]) and (len(cand_cks) == 1) and true_retained
    wrong_unique = (last_out["uniqueness_status"] == "UNIQUE_WITHIN_DECLARED_BUDGET") and not uniquely_identified

    final_preds = pre_reveal_chain[-1]["predictions"]
    exact_pred = 0
    abstained_comp = 0
    abstained_other = 0
    wrong_pred = 0
    per_target_eval: dict[str, Any] = {}
    for t, p in final_preds.items():
        truth = _z0_helpers.eval_generic_query(g_true, t)
        truth_json = list(truth) if isinstance(truth, tuple) else truth
        if p["status"] == "PREDICTED":
            ok = p["value"] == truth_json
            if ok:
                exact_pred += 1
            else:
                wrong_pred += 1
            per_target_eval[t] = {"status": "EXACT_PREDICTED" if ok else "WRONG_PREDICTED", "predicted": p["value"], "truth": truth_json}
        else:
            if p["reason"] == "COMPETING_CANDIDATE_PREDICTIONS":
                abstained_comp += 1
            else:
                abstained_other += 1
            per_target_eval[t] = {"status": "ABSTAINED", "reason": p["reason"], "n_distinct_values": p["n_distinct_values"], "truth": truth_json}

    return {
        "policy": policy_name,
        "menu_resolution": last_out["menu_resolution"],
        "n_queries": len(asked),
        "queries_asked": asked,
        "total_query_cost": round(total_cost, 3),
        "final_n_candidates": len(cand_cks),
        "uniqueness_status": last_out["uniqueness_status"],
        "true_candidate_retained": true_retained,
        "uniquely_identified": uniquely_identified,
        "wrong_unique": wrong_unique,
        "round0_competing_targets": round0_competing_targets,
        "independent_target_predictions": {
            "exact_predicted": exact_pred,
            "abstained_competing": abstained_comp,
            "abstained_other": abstained_other,
            "wrong_predicted": wrong_pred,
            "per_target": per_target_eval,
        },
        "pre_reveal_final_chain_sha256": pre_reveal_chain[-1]["chain_sha256"],
        "pre_reveal_round0": pre_reveal_chain[0],
    }


def run_phase_z0() -> dict[str, Any]:
    t0 = time.perf_counter()
    hist_receipt_sha = _sha256_file(HIST_Y5_RECEIPT)
    hist_proposer_sha = _sha256_file(HIST_Y5_PROPOSER)
    repaired_proposer_sha = _sha256_file(REPAIRED_PROPOSER)

    # 1. Reproduce Defect A (overlap validator rejects old Y5 request) and Defect B (old proposer ignores []).
    sample_rr, sample_tt = _y5._walks_pair(_y5.CTRL_A, 12)
    sample_obs = {"root_returns": sample_rr, "total_walks": sample_tt}
    sample_budget = {"n_vertices": 5, "max_edges": 7, "allow_self_loops": False, "require_all_reachable": True, "max_states_expanded": 300_000, "max_candidates": 64}

    defect_a_caught = False
    defect_a_error = ""
    try:
        validate_no_input_target_overlap(sample_obs, sample_budget, ["total_walks_len5", "root_returns_len6"])
    except ValueError as exc:
        defect_a_caught = "INPUT_TARGET_OVERLAP" in str(exc)
        defect_a_error = str(exc)
    assert defect_a_caught

    old_empty_out = _run_proposer(
        HIST_Y5_PROPOSER,
        {"observations": sample_obs, "budget": sample_budget, "query_grammar": []},
    )
    defect_b_reproduced = len(old_empty_out["query_selection"]["all_scored"]) == 12
    assert defect_b_reproduced

    # 2. Verify repaired proposer distinguishes omitted/None (DEFAULT_FROM_MISSING) vs explicit [] (DISABLED_EMPTY_MENU).
    rep_missing_out = _run_proposer(
        REPAIRED_PROPOSER,
        {"observations": sample_obs, "budget": sample_budget, "predict_targets": ["edge_count", "sink_count", "triangle_count_at_root", "in_degree_sorted"]},
    )
    rep_none_out = _run_proposer(
        REPAIRED_PROPOSER,
        {"observations": sample_obs, "budget": sample_budget, "query_grammar": None, "predict_targets": ["edge_count"]},
    )
    rep_empty_out = _run_proposer(
        REPAIRED_PROPOSER,
        {"observations": sample_obs, "budget": sample_budget, "query_grammar": [], "predict_targets": ["edge_count", "sink_count", "triangle_count_at_root", "in_degree_sorted"]},
    )
    assert rep_missing_out["menu_resolution"] == "DEFAULT_FROM_MISSING" and rep_missing_out["effective_menu_size"] == 12
    assert rep_none_out["menu_resolution"] == "DEFAULT_FROM_MISSING" and rep_none_out["effective_menu_size"] == 12
    assert rep_empty_out["menu_resolution"] == "DISABLED_EMPTY_MENU" and rep_empty_out["effective_menu_size"] == 0
    assert rep_empty_out["query_selection"]["selected"] == {} and rep_empty_out["query_selection"]["all_scored"] == []

    # 3. Separate recurrence extrapolation control (H=12 -> len15, allowed explicitly as separate control).
    extrap_targets = ["root_returns_len15", "total_walks_len15"]
    extrap_check = validate_no_input_target_overlap(sample_obs, sample_budget, extrap_targets, allow_recurrence_extrapolation=True)
    extrap_out = _run_proposer(
        REPAIRED_PROPOSER,
        {"observations": sample_obs, "budget": sample_budget, "query_grammar": [], "predict_targets": extrap_targets},
    )
    r16_true, t16_true = _y5._walks_pair(_y5.CTRL_A, 16)
    extrap_ctrl = {
        "status_note": "SEPARATE_RECURRENCE_EXTRAPOLATION_CONTROL_NOT_COUNTED_AS_INDEPENDENT_TARGET",
        "dependency_check": extrap_check,
        "n_candidates_at_round0": len(extrap_out["candidates_canonical"]),
        "predictions_at_round0": extrap_out["target_predictions_pre_reveal"],
        "truth": {"root_returns_len15": r16_true[15], "total_walks_len15": t16_true[15]},
        "all_exact_despite_multiple_candidates": (
            extrap_out["target_predictions_pre_reveal"]["root_returns_len15"]["status"] == "PREDICTED"
            and extrap_out["target_predictions_pre_reveal"]["root_returns_len15"]["value"] == r16_true[15]
            and extrap_out["target_predictions_pre_reveal"]["total_walks_len15"]["status"] == "PREDICTED"
            and extrap_out["target_predictions_pre_reveal"]["total_walks_len15"]["value"] == t16_true[15]
        ),
    }
    assert extrap_ctrl["all_exact_despite_multiple_candidates"] is True

    # 4. Replay historical Y5 suites strictly labeled NON_BLIND_HISTORICAL_REPLAY with independent competing targets!
    independent_targets = ["edge_count", "sink_count", "triangle_count_at_root", "in_degree_sorted"]
    # Validate zero overlap for independent targets
    validate_no_input_target_overlap(sample_obs, sample_budget, independent_targets, allow_recurrence_extrapolation=False)

    suites = _y5._build_fresh_seeded_digraphs() + _y5._extract_llmopt_subgraphs(n_target=4) + _y5._build_post_freeze_adversarial_pairs()
    # Prepend mandatory (A, B) control explicitly marked non-blind control
    replay_tasks = [
        {"task_id": "ctrl_A_nonblind", "family": "mandatory_5v_ab_control", "graph": _y5.CTRL_A, "counted_as_blind": False},
        {"task_id": "ctrl_B_nonblind", "family": "mandatory_5v_ab_control", "graph": _y5.CTRL_B, "counted_as_blind": False},
    ] + [dict(t, counted_as_blind=False) for t in suites]

    agg_by_policy: dict[str, dict[str, int]] = {}
    task_rows: list[dict[str, Any]] = []
    any_competing_round0 = False
    separation_example_non_unique_exact_vs_abstain: dict[str, Any] | None = None

    for task in replay_tasks:
        g_true = task["graph"]
        n_v = len(g_true)
        rr, tt = _y5._walks_pair(g_true, 12)
        bud = {
            "n_vertices": n_v,
            "max_edges": 7 if n_v == 5 else 8,
            "allow_self_loops": False,
            "require_all_reachable": True,
            "max_states_expanded": 120_000,
            "max_candidates": 48,
        }
        init_obs = {"root_returns": rr, "total_walks": tt}
        pol_outs: dict[str, Any] = {}
        # Run empty_menu_disabled (explicit []) + default-from-missing (None) for expected_info_per_cost, minimax, random
        configs: list[tuple[str, list[list[Any]] | None, str]] = [
            ("empty_menu_disabled", [], "expected_info_per_cost"),
            ("expected_info_per_cost_missing_default", None, "expected_info_per_cost"),
            ("minimax_worst_partition_explicit", [[q, c] for q, c in _z0_helpers.DEFAULT_QUERY_GRAMMAR], "minimax_worst_partition"),
            ("random_choice_explicit", [[q, c] for q, c in _z0_helpers.DEFAULT_QUERY_GRAMMAR], "random_choice"),
        ]
        for label, g_spec, pol in configs:
            res = _eval_repaired_rollout(
                g_true,
                init_obs,
                bud,
                g_spec,
                pol,
                independent_targets,
                max_rounds=2,
                seed=f"phase-z0-{task['task_id']}-{label}",
            )
            pol_outs[label] = res
            if res["round0_competing_targets"]:
                any_competing_round0 = True
            if (
                separation_example_non_unique_exact_vs_abstain is None
                and label == "empty_menu_disabled"
                and not res["uniquely_identified"]
                and res["true_candidate_retained"]
                and res["independent_target_predictions"]["exact_predicted"] >= 1
                and res["independent_target_predictions"]["abstained_competing"] >= 1
            ):
                separation_example_non_unique_exact_vs_abstain = {
                    "task_id": task["task_id"],
                    "n_candidates": res["final_n_candidates"],
                    "true_candidate_retained": res["true_candidate_retained"],
                    "uniquely_identified": res["uniquely_identified"],
                    "independent_target_predictions": res["independent_target_predictions"],
                }
            agg = agg_by_policy.setdefault(
                label,
                {
                    "tasks": 0,
                    "true_candidate_retained": 0,
                    "uniquely_identified": 0,
                    "wrong_unique": 0,
                    "total_queries": 0,
                    "exact_predicted": 0,
                    "abstained_competing": 0,
                    "abstained_other": 0,
                    "wrong_predicted": 0,
                },
            )
            agg["tasks"] += 1
            agg["true_candidate_retained"] += int(res["true_candidate_retained"])
            agg["uniquely_identified"] += int(res["uniquely_identified"])
            agg["wrong_unique"] += int(res["wrong_unique"])
            agg["total_queries"] += int(res["n_queries"])
            itp = res["independent_target_predictions"]
            agg["exact_predicted"] += itp["exact_predicted"]
            agg["abstained_competing"] += itp["abstained_competing"]
            agg["abstained_other"] += itp["abstained_other"]
            agg["wrong_predicted"] += itp["wrong_predicted"]

        task_rows.append(
            {
                "task_id": task["task_id"],
                "family": task["family"],
                "blind_status": "NON_BLIND_HISTORICAL_REPLAY",
                "counted_as_blind": False,
                "policies": {
                    k: {kk: vv for kk, vv in v.items() if kk != "pre_reveal_round0"}
                    for k, v in pol_outs.items()
                },
            }
        )

    assert any_competing_round0 is True
    assert agg_by_policy["empty_menu_disabled"]["total_queries"] == 0
    assert all(v["wrong_unique"] == 0 and v["wrong_predicted"] == 0 for v in agg_by_policy.values())

    # Double-check historical Y5 receipt stayed untouched
    assert _sha256_file(HIST_Y5_RECEIPT) == hist_receipt_sha

    receipt = {
        "experiment_id": "phase_z0_y5_measurement_repair_2026_12_21z",
        "study": "PHASE_Z0_Y5_MEASUREMENT_OF_SUCCESS_REPAIR",
        "evaluation_module": "llmopt/weightspace/phase_z0_y5_measurement_repair.py",
        "evaluation_module_sha256": _sha256_file(Path(__file__).resolve()),
        "repaired_proposer_path": "llmopt/weightspace/phase_z0_repaired_y5_proposer.py",
        "repaired_proposer_sha256": repaired_proposer_sha,
        "scipy_imported": "scipy" in sys.modules,
        "exposure": {
            "prior_session_exposure": "PHASE_S_THROUGH_Y_AUTHOR",
            "comparator_phase_z_material_seen": False,
            "blind_status_of_y5_replay": "NON_BLIND_HISTORICAL_REPLAY",
            "counted_as_blind": False,
        },
        "historical_y5_preserved_untouched": {
            "receipt_relpath": "logs/research_2026_12_21y/phase_y5_hidden_feedback_and_mechanism_separation0.json",
            "receipt_sha256": hist_receipt_sha,
            "proposer_sha256": hist_proposer_sha,
            "superseded_claims": [
                "Y5 untouched_unanimous_correct 32/32 (input-to-target overlap: total_walks_len5 & root_returns_len6 were present in len-12 observations)",
                "Y5 regime1 query_grammar=[] call (old proposer converted [] to DEFAULT_QUERY_GRAMMAR instead of disabling queries)",
            ],
        },
        "input_to_target_dependency_table": INPUT_TO_TARGET_DEPENDENCY_TABLE,
        "defect_reproductions": {
            "defect_a_overlap_rejected_fail_closed": defect_a_caught,
            "defect_a_error_message": defect_a_error,
            "defect_b_old_proposer_ignored_empty_menu": defect_b_reproduced,
            "defect_b_old_empty_menu_all_scored_len": len(old_empty_out["query_selection"]["all_scored"]),
        },
        "menu_semantics_verification": {
            "omitted_menu_resolution": rep_missing_out["menu_resolution"],
            "omitted_menu_effective_size": rep_missing_out["effective_menu_size"],
            "none_menu_resolution": rep_none_out["menu_resolution"],
            "none_menu_effective_size": rep_none_out["effective_menu_size"],
            "explicit_empty_menu_resolution": rep_empty_out["menu_resolution"],
            "explicit_empty_menu_effective_size": rep_empty_out["effective_menu_size"],
            "explicit_empty_menu_selected": rep_empty_out["query_selection"]["selected"],
        },
        "competing_predictions_present_at_round0": any_competing_round0,
        "non_unique_retained_exact_vs_abstain_witness": separation_example_non_unique_exact_vs_abstain,
        "recurrence_extrapolation_control": extrap_ctrl,
        "policy_aggregates_nonblind_replay_18_tasks": agg_by_policy,
        "task_results": task_rows,
        "all_verdicts_pass": (
            defect_a_caught
            and defect_b_reproduced
            and rep_empty_out["menu_resolution"] == "DISABLED_EMPTY_MENU"
            and agg_by_policy["empty_menu_disabled"]["total_queries"] == 0
            and any_competing_round0
            and extrap_ctrl["all_exact_despite_multiple_candidates"]
            and all(v["wrong_unique"] == 0 and v["wrong_predicted"] == 0 for v in agg_by_policy.values())
        ),
        "wall_seconds": round(time.perf_counter() - t0, 3),
        "peak_rss_bytes": _peak_rss_bytes(),
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


if __name__ == "__main__":
    rec = run_phase_z0()
    print(
        json.dumps(
            {
                "status": "OK" if rec["all_verdicts_pass"] else "FAIL",
                "out": "logs/research_2026_12_21z/phase_z0_y5_measurement_repair0.json",
                "defect_a_caught": rec["defect_reproductions"]["defect_a_overlap_rejected_fail_closed"],
                "defect_b_reproduced": rec["defect_reproductions"]["defect_b_old_proposer_ignored_empty_menu"],
                "competing_round0": rec["competing_predictions_present_at_round0"],
                "aggregates": rec["policy_aggregates_nonblind_replay_18_tasks"],
                "wall_s": rec["wall_seconds"],
            },
            indent=2,
        )
    )
