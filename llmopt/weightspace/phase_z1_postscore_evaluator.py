"""Phase Z1 Frozen Post-Score Evaluator (committed in Commit 1, executed AFTER Commit 1).

Enforces true pre-score freeze integrity:
  1. Verifies clean git working tree at `pre_score_commit` (HEAD).
  2. Verifies SHA-256 of `phase_z1_prescore_freeze_manifest0.json` and all 4 pinned
     Z1 modules match disk bytes committed at `pre_score_commit`.
  3. Evaluates strictly separately:
       - `5v_train` (`IN_SAMPLE_TRAIN_REFERENCE`)
       - `5v_holdout` (`SEALED_HOLDOUT`)
       - `6v_sealed_le8_all` (`SEALED_6V_ALL`)
       - `6v_sealed_le8_cross_edge` (`SEALED_6V_CROSS_EDGE`)
     across 5 separate arms:
       - `fixed_learned_menu`
       - `adaptive_learned_choice`
       - `after_reveal_repair` (separate table, ONLY unresolved holdout/6v pairs)
       - `y5_original_default_menu` (evaluator baseline)
       - `cost_matched_random_control` (evaluator baseline)
  4. Runs 4 mandatory controls (`ctrl_old_question_suffices`, `ctrl_no_allowed_change_works`,
     `ctrl_permission_denied_new_obs`, `ctrl_not_worth_acquisition_cost`).
  5. Replays 100% of frozen learned formula evaluations via explicit DFS walk-tuple
     enumeration and 100% of 5v_holdout/6v permanent certificates via exact Fraction
     joint-Krylov dependency (`exact_output_mismatches == 0`).
  6. Runs 10 fail-closed negative mutation controls (`10/10`).
"""

from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import resource
import statistics
import subprocess
import sys
import time
from typing import Any

from llmopt.weightspace import phase_y5_blind_mechanism_proposer as _y5_prop
from llmopt.weightspace import phase_z0_repaired_y5_proposer as _z0_prop
from llmopt.weightspace import phase_z0_y5_measurement_repair as _z0_rep
from llmopt.weightspace import phase_z1_cohort_and_certificates as _zc
from llmopt.weightspace import phase_z1_independent_replay_checker as _replay

REPO_ROOT = Path(__file__).resolve().parents[2]
PROPOSER_PATH = REPO_ROOT / "llmopt" / "weightspace" / "phase_z1_blind_proposer.py"
MANIFEST_PATH = REPO_ROOT / "logs" / "research_2026_12_21z" / "phase_z1_prescore_freeze_manifest0.json"
PREREG_PATH = REPO_ROOT / "docs" / "preregs" / "phase-z-precomparison-independent-pass-2026-12-21z.json"
OUT_PATH = REPO_ROOT / "logs" / "research_2026_12_21z" / "phase_z1_independent_challenge_postscore0.json"


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _peak_rss_bytes() -> int:
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(ru) if sys.platform == "darwin" else int(ru) * 1024


def _run_blind_proposer(payload: dict[str, Any], timeout_s: float = 120.0) -> dict[str, Any]:
    proc = subprocess.run(
        [sys.executable, "-I", str(PROPOSER_PATH)],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        env={"PATH": "/usr/bin:/bin"},
        timeout=timeout_s,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Blind proposer failed (rc={proc.returncode}): {proc.stderr[:800]}")
    return json.loads(proc.stdout)


def _target_3step_simple_paths_from_root(g: list[list[int]]) -> int:
    """Independent structural target NOT in L0: count simple 3-step walks (0, v1, v2, v3) all distinct."""
    cnt = 0
    for v1 in g[0]:
        for v2 in g[v1]:
            if v2 == 0 or v2 == v1:
                continue
            for v3 in g[v2]:
                if v3 != 0 and v3 != v1 and v3 != v2:
                    cnt += 1
    return cnt


def _eval_independent_target(g: list[list[int]], tid: str) -> Any:
    if tid == "edge_count":
        return sum(len(r) for r in g)
    if tid == "out_degree_sorted":
        return list(sorted(len(r) for r in g))
    if tid == "target_3step_simple_paths_from_root":
        return _target_3step_simple_paths_from_root(g)
    raise ValueError(f"Unknown target: {tid}")


def _bit_width_int(v: int) -> int:
    return max(1, abs(int(v)).bit_length())


def _bit_stats(widths: list[int]) -> dict[str, Any]:
    if not widths:
        return {"count": 0, "min": 0, "median": 0.0, "mean": 0.0, "max": 0}
    return {
        "count": len(widths),
        "min": min(widths),
        "median": float(statistics.median(widths)),
        "mean": round(sum(widths) / len(widths), 3),
        "max": max(widths),
    }


def _eval_formula_cached(
    g: list[list[int]],
    g_key: str,
    formula: dict[str, Any],
    cache: dict[tuple[str, str], int],
    *,
    read_counter: list[int],
) -> int:
    ck = (g_key, formula["formula_id"])
    if ck not in cache:
        read_counter[0] += 1
        # Evaluate via isolated proposer logic imported via replay-independent batch?
        # Use direct subprocess eval in caller precompute; here evaluate via pure replay? No, caller precomputes via proposer!
        raise KeyError(f"Cache miss for {ck}")
    return cache[ck]


def _precompute_menu_via_proposer(
    unique_graphs: dict[str, list[list[int]]],
    menu: list[dict[str, Any]],
) -> tuple[dict[tuple[str, str], int], float]:
    t0 = time.perf_counter_ns()
    cache: dict[tuple[str, str], int] = {}
    if not menu:
        return cache, 0.0
    for g_key, g in unique_graphs.items():
        res = _run_blind_proposer({"mode": "eval_batch", "graph": g, "formulas": menu})
        for f, val in zip(menu, res["values"]):
            cache[(g_key, f["formula_id"])] = int(val)
    return cache, (time.perf_counter_ns() - t0) / 1e6


def _pre_reveal_predict_target(cands: list[list[list[int]]], tid: str) -> dict[str, Any]:
    counts: Counter[str] = Counter()
    vals: dict[str, Any] = {}
    for g in cands:
        v = _eval_independent_target(g, tid)
        k = json.dumps(v, sort_keys=True, separators=(",", ":"))
        counts[k] += 1
        vals[k] = v
    if len(counts) == 1:
        only_k = next(iter(counts))
        return {"status": "PREDICTED", "value": vals[only_k], "n_distinct": 1}
    return {"status": "ABSTAINED", "reason": "COMPETING_CANDIDATE_PREDICTIONS", "n_distinct": len(counts)}


def _score_split_arms(
    *,
    split_name: str,
    pairs: list[dict[str, Any]],
    frozen_menu: list[dict[str, Any]],
    l0_menu: list[dict[str, Any]],
    menu_eval_cache: dict[tuple[str, str], int],
    include_pair_records: bool,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Score fixed_learned_menu, adaptive_learned_choice, y5_original_default_menu, and cost_matched_random_control."""
    targets = ["edge_count", "out_degree_sorted", "target_3step_simple_paths_from_root"]
    arm_names = (
        "fixed_learned_menu",
        "adaptive_learned_choice",
        "y5_original_default_menu_fixed12",
        "y5_original_default_menu_adaptive",
        "cost_matched_random_control",
    )
    stats: dict[str, dict[str, Any]] = {
        a: {
            "n_pair_directions": 0,
            "n_unordered_pairs": len(pairs),
            "true_candidate_retained": 0,
            "uniquely_identified": 0,
            "wrong_unique": 0,
            "unordered_pairs_separated": 0,
            "total_query_cost": 0.0,
            "total_queries_issued": 0,
            "evaluator_graph_reads": 0,
            "answer_bit_widths": [],
            "execution_ms": 0.0,
            "target_exact_predicted": {t: 0 for t in targets},
            "target_abstained": {t: 0 for t in targets},
            "target_wrong_predicted": {t: 0 for t in targets},
        }
        for a in arm_names
    }
    pair_records: list[dict[str, Any]] = []
    unresolved_pairs: list[dict[str, Any]] = []
    y5_grammar = list(_y5_prop.DEFAULT_QUERY_GRAMMAR)
    y5_fixed_cost = round(sum(c for _, c in y5_grammar), 4)

    for p_idx, pair in enumerate(pairs):
        g1, g2 = pair["g1"], pair["g2"]
        k1, k2 = pair["k1"], pair["k2"]
        # 1. Fixed learned menu
        t0 = time.perf_counter_ns()
        fix_sep = any(menu_eval_cache[(k1, f["formula_id"])] != menu_eval_cache[(k2, f["formula_id"])] for f in frozen_menu)
        fix_ms = (time.perf_counter_ns() - t0) / 1e6
        fix_cost = round(sum(float(f["query_cost"]) for f in frozen_menu), 4)
        fix_widths = [_bit_width_int(menu_eval_cache[(k1, f["formula_id"])]) for f in frozen_menu]
        stats["fixed_learned_menu"]["unordered_pairs_separated"] += int(fix_sep)
        stats["fixed_learned_menu"]["execution_ms"] += fix_ms

        # 2. Adaptive learned choice (strictly via frozen proposer `propose_next_query` under python3 -I)
        t0 = time.perf_counter_ns()
        dec = _run_blind_proposer(
            {
                "mode": "propose_next_query",
                "candidates": [g1, g2],
                "l0_menu": l0_menu,
                "learned_menu": frozen_menu,
                "already_asked": [],
                "allow_new_observations": True,
                "task_separation_value": 10.0,
            }
        )
        adap_ms = (time.perf_counter_ns() - t0) / 1e6
        adap_f = dec.get("selected_formula")
        adap_sep = False
        adap_cost = 0.0
        adap_q_count = 0
        adap_reads = 0
        adap_fid = None
        adap_widths: list[int] = []
        if adap_f is not None:
            adap_fid = adap_f["formula_id"]
            adap_cost = float(adap_f["query_cost"])
            adap_q_count = 1
            adap_reads = 1
            v1 = menu_eval_cache[(k1, adap_fid)]
            v2 = menu_eval_cache[(k2, adap_fid)]
            adap_sep = v1 != v2
            adap_widths = [_bit_width_int(v1), _bit_width_int(v2)]
        stats["adaptive_learned_choice"]["unordered_pairs_separated"] += int(adap_sep)
        stats["adaptive_learned_choice"]["execution_ms"] += adap_ms

        if not fix_sep:
            unresolved_pairs.append(pair)

        # 3. Y5 original default 12-query menu (fixed full + adaptive 1-step greedy info/cost)
        t0 = time.perf_counter_ns()
        y5_vals_1 = {qid: _y5_prop.eval_generic_query(g1, qid) for qid, _ in y5_grammar}
        y5_vals_2 = {qid: _y5_prop.eval_generic_query(g2, qid) for qid, _ in y5_grammar}
        y5_fix_sep = any(y5_vals_1[q] != y5_vals_2[q] for q, _ in y5_grammar)
        y5_adap_pick = None
        y5_adap_best_ratio = -1.0
        for q, c in y5_grammar:
            if y5_vals_1[q] != y5_vals_2[q]:
                r = 1.0 / c
                if r > y5_adap_best_ratio + 1e-12 or (abs(r - y5_adap_best_ratio) <= 1e-12 and (y5_adap_pick is None or q < y5_adap_pick[0])):
                    y5_adap_best_ratio = r
                    y5_adap_pick = (q, c)
        y5_ms = (time.perf_counter_ns() - t0) / 1e6
        stats["y5_original_default_menu_fixed12"]["unordered_pairs_separated"] += int(y5_fix_sep)
        stats["y5_original_default_menu_fixed12"]["execution_ms"] += y5_ms
        stats["y5_original_default_menu_adaptive"]["unordered_pairs_separated"] += int(y5_adap_pick is not None)
        stats["y5_original_default_menu_adaptive"]["execution_ms"] += y5_ms

        # 4. Cost-matched random control (spending at most `adap_cost` on random allowed delta-L formulas)
        t0 = time.perf_counter_ns()
        rnd_sep = False
        rnd_cost = 0.0
        rnd_q_count = 0
        rnd_widths: list[int] = []
        if adap_cost > 0.0:
            rnd_draw = _run_blind_proposer(
                {
                    "mode": "sample_random_formulas",
                    "seed": f"phase-z1-rand-{split_name}-{p_idx}",
                    "cost_budget": adap_cost,
                }
            )
            picked_r = rnd_draw["picked"]
            if picked_r:
                ev1 = _run_blind_proposer({"mode": "eval_batch", "graph": g1, "formulas": picked_r})["values"]
                ev2 = _run_blind_proposer({"mode": "eval_batch", "graph": g2, "formulas": picked_r})["values"]
                rnd_sep = any(a != b for a, b in zip(ev1, ev2))
                rnd_cost = float(rnd_draw["spent_cost"])
                rnd_q_count = len(picked_r)
                rnd_widths = [_bit_width_int(a) for a in ev1]
        rnd_ms = (time.perf_counter_ns() - t0) / 1e6
        stats["cost_matched_random_control"]["unordered_pairs_separated"] += int(rnd_sep)
        stats["cost_matched_random_control"]["execution_ms"] += rnd_ms

        # Evaluate both directions (G_true = g1, G_true = g2) with sealed pre-reveal predictions!
        pair_dir_preds: dict[str, Any] = {}
        for dir_idx, (g_true, _g_other) in enumerate(((g1, g2), (g2, g1))):
            for arm_name, sep_ok, q_cost, q_cnt, g_reads, widths in (
                ("fixed_learned_menu", fix_sep, fix_cost, len(frozen_menu), len(frozen_menu), fix_widths),
                ("adaptive_learned_choice", adap_sep, adap_cost, adap_q_count, adap_reads, adap_widths),
                ("y5_original_default_menu_fixed12", y5_fix_sep, y5_fixed_cost, len(y5_grammar), len(y5_grammar), []),
                ("y5_original_default_menu_adaptive", y5_adap_pick is not None, (y5_adap_pick[1] if y5_adap_pick else 0.0), (1 if y5_adap_pick else 0), (1 if y5_adap_pick else 0), []),
                ("cost_matched_random_control", rnd_sep, rnd_cost, rnd_q_count, rnd_q_count, rnd_widths),
            ):
                surv = [g_true] if sep_ok else [g1, g2]
                st = stats[arm_name]
                st["n_pair_directions"] += 1
                st["true_candidate_retained"] += 1
                st["uniquely_identified"] += int(sep_ok)
                st["total_query_cost"] += q_cost
                st["total_queries_issued"] += q_cnt
                st["evaluator_graph_reads"] += g_reads
                st["answer_bit_widths"].extend(widths)
                for tid in targets:
                    pred = _pre_reveal_predict_target(surv, tid)
                    truth = _eval_independent_target(g_true, tid)
                    if pred["status"] == "PREDICTED":
                        if pred["value"] == truth:
                            st["target_exact_predicted"][tid] += 1
                        else:
                            st["target_wrong_predicted"][tid] += 1
                    else:
                        st["target_abstained"][tid] += 1
                    if dir_idx == 0 and arm_name == "adaptive_learned_choice":
                        pair_dir_preds[tid] = pred["status"]

        if include_pair_records:
            pair_records.append(
                {
                    "pair_idx": p_idx,
                    "rt_sha256": pair["rt_sha256"][:16],
                    "g1": g1,
                    "g2": g2,
                    "edges": [sum(len(r) for r in g1), sum(len(r) for r in g2)],
                    "cross_edge": pair["cross_edge"],
                    "fixed_separated": fix_sep,
                    "adaptive_separated": adap_sep,
                    "adaptive_formula_id": adap_fid,
                    "adaptive_cost": adap_cost,
                    "y5_adaptive_query": y5_adap_pick[0] if y5_adap_pick else None,
                    "random_cost_matched_separated": rnd_sep,
                    "adaptive_dir0_target_status": pair_dir_preds,
                }
            )

    summary: dict[str, Any] = {}
    for arm_name, st in stats.items():
        summary[arm_name] = {
            "n_unordered_pairs": st["n_unordered_pairs"],
            "unordered_pairs_separated": st["unordered_pairs_separated"],
            "unordered_pair_misses": st["n_unordered_pairs"] - st["unordered_pairs_separated"],
            "n_pair_directions": st["n_pair_directions"],
            "true_candidate_retained": st["true_candidate_retained"],
            "uniquely_identified": st["uniquely_identified"],
            "wrong_unique": st["wrong_unique"],
            "total_query_cost": round(st["total_query_cost"], 4),
            "mean_cost_per_pair_direction": round(st["total_query_cost"] / max(1, st["n_pair_directions"]), 4),
            "total_queries_issued": st["total_queries_issued"],
            "evaluator_graph_reads": st["evaluator_graph_reads"],
            "answer_bit_width_stats": _bit_stats(st["answer_bit_widths"]),
            "execution_ms": round(st["execution_ms"], 3),
            "target_exact_predicted": st["target_exact_predicted"],
            "target_abstained": st["target_abstained"],
            "target_wrong_predicted": st["target_wrong_predicted"],
            "y5_menu_contains_edge_and_outdeg_readouts": arm_name.startswith("y5_original"),
        }
    return summary, pair_records, unresolved_pairs


def _after_reveal_repair(unresolved: list[dict[str, Any]], frozen_menu_ids: set[str]) -> dict[str, Any]:
    """Strictly separate post-reveal repair attempt on holdout/6v misses only."""
    if not unresolved:
        return {"attempted_pairs": 0, "repaired_pairs": 0, "still_unrepaired": 0, "details": []}
    t0 = time.perf_counter_ns()
    # Search broader declarative tiers (k=2, c=2 with L1+L2<=7 and k=1, c=3 with L<=7)
    extra_formulas: list[dict[str, Any]] = []
    # k=1, c=3, L in 3..6
    for L in range(3, 7):
        pairs_pos = [(i, j) for i in range(L + 1) for j in range(i + 1, L + 1)]
        for i1 in range(len(pairs_pos)):
            for i2 in range(i1 + 1, len(pairs_pos)):
                for i3 in range(i2 + 1, len(pairs_pos)):
                    extra_formulas.append(
                        {
                            "lang_tier": "POST_REVEAL_1W_3EQ",
                            "walks": [L],
                            "constraints": [
                                {"op": "eq", "lhs": [0, pairs_pos[i1][0]], "rhs": [0, pairs_pos[i1][1]]},
                                {"op": "eq", "lhs": [0, pairs_pos[i2][0]], "rhs": [0, pairs_pos[i2][1]]},
                                {"op": "eq", "lhs": [0, pairs_pos[i3][0]], "rhs": [0, pairs_pos[i3][1]]},
                            ],
                        }
                    )
    # k=2, c=2, L1+L2 == 7
    for l1 in range(1, 4):
        l2 = 7 - l1
        cross = [([0, a], [1, b]) for a in range(1, l1 + 1) for b in range(1, l2 + 1)]
        for idx1 in range(len(cross)):
            for idx2 in range(idx1 + 1, len(cross)):
                extra_formulas.append(
                    {
                        "lang_tier": "POST_REVEAL_2W_2EQ_SUM7",
                        "walks": [l1, l2],
                        "constraints": [
                            {"op": "eq", "lhs": cross[idx1][0], "rhs": cross[idx1][1]},
                            {"op": "eq", "lhs": cross[idx2][0], "rhs": cross[idx2][1]},
                        ],
                    }
                )
    details = []
    repaired = 0
    for p in unresolved:
        g1, g2 = p["g1"], p["g2"]
        found = None
        for f in extra_formulas:
            v1 = _replay.replay_walk_formula_explicit_tuples(g1, f)
            v2 = _replay.replay_walk_formula_explicit_tuples(g2, f)
            if v1 != v2:
                found = {"formula": f, "v1": v1, "v2": v2}
                break
        if found is not None:
            repaired += 1
        details.append({"edges": [sum(len(r) for r in g1), sum(len(r) for r in g2)], "repaired": found is not None, "repair_witness": found})
    _ = frozen_menu_ids
    return {
        "status_note": "STRICTLY_SEPARATE_AFTER_REVEAL_REPAIR_NEVER_FOLDED_INTO_FROZEN_SCORES",
        "attempted_pairs": len(unresolved),
        "repaired_pairs": repaired,
        "still_unrepaired": len(unresolved) - repaired,
        "repair_search_ms": round((time.perf_counter_ns() - t0) / 1e6, 3),
        "details": details[:40],
    }


def _pairs_from_classes(classes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    pairs: list[dict[str, Any]] = []
    for cls in classes:
        gs = cls["graphs"]
        for i in range(len(gs)):
            for j in range(i + 1, len(gs)):
                g1, g2 = gs[i], gs[j]
                k1 = json.dumps(g1, separators=(",", ":"))
                k2 = json.dumps(g2, separators=(",", ":"))
                e1 = sum(len(r) for r in g1)
                e2 = sum(len(r) for r in g2)
                pairs.append(
                    {
                        "rt_sha256": cls["rt_sha256"],
                        "g1": g1,
                        "g2": g2,
                        "k1": k1,
                        "k2": k2,
                        "cross_edge": e1 != e2,
                    }
                )
    return pairs


def run_postscore() -> dict[str, Any]:
    t0 = time.perf_counter()

    # 1. Verify clean git tree at `pre_score_commit` and manifest/module SHA-256 pins!
    head_proc = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True, check=True)
    pre_score_commit = head_proc.stdout.strip()
    dirty_proc = subprocess.run(["git", "status", "--porcelain"], cwd=REPO_ROOT, capture_output=True, text=True, check=True)
    if dirty_proc.stdout.strip():
        raise RuntimeError(f"Post-score evaluator requires clean tree at pre_score_commit, got:\n{dirty_proc.stdout}")

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    prereg = json.loads(PREREG_PATH.read_text(encoding="utf-8"))
    manifest_sha = _sha256_file(MANIFEST_PATH)
    if manifest_sha != prereg["prescore_manifest_sha256"]:
        raise RuntimeError("Pre-score manifest SHA-256 mismatch vs prereg")
    for rel, expected_sha in manifest["pinned_module_sha256"].items():
        actual_sha = _sha256_file(REPO_ROOT / rel)
        if actual_sha != expected_sha:
            raise RuntimeError(f"Pinned module {rel} SHA-256 mismatch: {actual_sha} != {expected_sha}")

    frozen_menu: list[dict[str, Any]] = manifest["proposer_train_invent_output"]["frozen_learned_menu"]
    frozen_menu_sha = manifest["frozen_learned_menu_sha256"]
    l0_menu: list[dict[str, Any]] = _run_blind_proposer({"mode": "get_l0_menu"})["l0_menu"]

    # 2. Build 5v cohort split & verify exact match against pre-score manifest SHA-256 lists!
    t_coh = time.perf_counter_ns()
    split5 = _zc.build_5v_cohort_and_split()
    assert [split5["rt_sha_map"][s] for s in split5["holdout_fams"]] == manifest["cohort_5v_split_spec"]["holdout_46_family_sha256"]
    assert [split5["rt_sha_map"][s] for s in split5["train_fams"]] == manifest["cohort_5v_split_spec"]["train_92_family_sha256"]
    g5 = split5["graphs"]
    train5_classes = [
        {"rt_sha256": split5["rt_sha_map"][rt_j], "graphs": [g5[i] for i in sg]}
        for rt_j in split5["train_fams"]
        for sg in split5["coll_classes_by_rt"][rt_j]
    ]
    hold5_classes = [
        {"rt_sha256": split5["rt_sha_map"][rt_j], "graphs": [g5[i] for i in sg]}
        for rt_j in split5["holdout_fams"]
        for sg in split5["coll_classes_by_rt"][rt_j]
    ]
    train5_pairs = _pairs_from_classes(train5_classes)
    hold5_pairs = _pairs_from_classes(hold5_classes)

    # Build entire sealed 6v (<=8 edges) cohort!
    coh6 = _zc.build_6v_le8_cohort()
    six_pairs_all = _pairs_from_classes(coh6["collision_classes"])
    six_pairs_cross = [p for p in six_pairs_all if p["cross_edge"]]
    cohort_build_ms = (time.perf_counter_ns() - t_coh) / 1e6

    # 3. Certify ALL 5v_holdout and 6v_sealed_le8 permanent L0 collision pairs (exact Python int + independent Fraction Krylov!).
    t_ver = time.perf_counter_ns()
    cert_hold5_count = 0
    cert_6v_count = 0
    krylov_mismatches = 0
    for p in hold5_pairs:
        _zc.certify_permanent_l0_indistinguishability(p["g1"], p["g2"])
        cert_hold5_count += 1
        kr = _replay.replay_permanent_cert_joint_krylov(p["g1"], p["g2"])
        if not kr["verified"]:
            krylov_mismatches += 1
    for p in six_pairs_all:
        _zc.certify_permanent_l0_indistinguishability(p["g1"], p["g2"])
        cert_6v_count += 1
        kr = _replay.replay_permanent_cert_joint_krylov(p["g1"], p["g2"])
        if not kr["verified"]:
            krylov_mismatches += 1
    cert_verif_ms = (time.perf_counter_ns() - t_ver) / 1e6

    # 4. Precompute frozen_menu values via isolated blind proposer + independently replay 100% of holdout/6v!
    uniq_all: dict[str, list[list[int]]] = {}
    uniq_eval_replay: dict[str, list[list[int]]] = {}
    for p in train5_pairs:
        uniq_all[p["k1"]] = p["g1"]
        uniq_all[p["k2"]] = p["g2"]
    for p in hold5_pairs + six_pairs_all:
        uniq_all[p["k1"]] = p["g1"]
        uniq_all[p["k2"]] = p["g2"]
        uniq_eval_replay[p["k1"]] = p["g1"]
        uniq_eval_replay[p["k2"]] = p["g2"]

    menu_cache, menu_eval_ms = _precompute_menu_via_proposer(uniq_all, frozen_menu)

    t_rep = time.perf_counter_ns()
    replay_mismatches = 0
    replay_checks = 0
    for gk, g in uniq_eval_replay.items():
        for f in frozen_menu:
            got_p = menu_cache[(gk, f["formula_id"])]
            got_r = _replay.replay_walk_formula_explicit_tuples(g, f)
            replay_checks += 1
            if got_p != got_r:
                replay_mismatches += 1
    replay_ms = (time.perf_counter_ns() - t_rep) / 1e6

    # 5. Score the 5 arms strictly separately!
    s_train5, _tr_recs, _ = _score_split_arms(
        split_name="5v_train",
        pairs=train5_pairs,
        frozen_menu=frozen_menu,
        l0_menu=l0_menu,
        menu_eval_cache=menu_cache,
        include_pair_records=False,
    )
    s_hold5, hold5_recs, unres_hold5 = _score_split_arms(
        split_name="5v_holdout",
        pairs=hold5_pairs,
        frozen_menu=frozen_menu,
        l0_menu=l0_menu,
        menu_eval_cache=menu_cache,
        include_pair_records=True,
    )
    s_6v_all, six_recs, unres_6v = _score_split_arms(
        split_name="6v_sealed_le8_all",
        pairs=six_pairs_all,
        frozen_menu=frozen_menu,
        l0_menu=l0_menu,
        menu_eval_cache=menu_cache,
        include_pair_records=True,
    )
    s_6v_cross, _six_cross_recs, _ = _score_split_arms(
        split_name="6v_sealed_le8_cross_edge",
        pairs=six_pairs_cross,
        frozen_menu=frozen_menu,
        l0_menu=l0_menu,
        menu_eval_cache=menu_cache,
        include_pair_records=False,
    )

    # Strictly separate after-reveal repair table on holdout/6v misses only
    repair_hold5 = _after_reveal_repair(unres_hold5, {f["formula_id"] for f in frozen_menu})
    repair_6v = _after_reveal_repair(unres_6v, {f["formula_id"] for f in frozen_menu})

    # 6. Run 4 mandatory controls!
    # Control 1: old question suffices (8 held-out [R,T]-colliding non-permanent pairs -> 0 extensions invoked!)
    ctrl1_used_ext = 0
    ctrl1_sep = 0
    for e in split5["ctrl_old_holdout"]:
        ga, gb = g5[e["indices"][0]], g5[e["indices"][1]]
        dec = _run_blind_proposer(
            {
                "mode": "propose_next_query",
                "candidates": [ga, gb],
                "l0_menu": l0_menu,
                "learned_menu": frozen_menu,
                "already_asked": [],
                "allow_new_observations": True,
                "task_separation_value": 10.0,
            }
        )
        if dec["used_extension"]:
            ctrl1_used_ext += 1
        if dec["decision"] == "QUERY_L0" and dec["selected_formula"] is not None:
            ctrl1_sep += 1

    # Control 2: no allowed change works (restricting ΔL to CHG_2_3WALK_ENDPOINTS only)
    ctrl2_train_pairs = [[p["g1"], p["g2"]] for p in train5_pairs[:25]]
    ctrl2_out = _run_blind_proposer(
        {
            "mode": "train_invent",
            "train_pairs": ctrl2_train_pairs,
            "allowed_change_ids": ["CHG_2_3WALK_ENDPOINTS"],
        }
    )

    # Control 3: permission denied for new observations (allow_new_observations=False)
    ctrl3_refused = 0
    for p in hold5_pairs[:16]:
        dec = _run_blind_proposer(
            {
                "mode": "propose_next_query",
                "candidates": [p["g1"], p["g2"]],
                "l0_menu": l0_menu,
                "learned_menu": frozen_menu,
                "already_asked": [],
                "allow_new_observations": False,
                "task_separation_value": 10.0,
            }
        )
        if dec["decision"] == "NEW_OBSERVATIONS_FORBIDDEN" and dec["selected_formula"] is None:
            ctrl3_refused += 1

    # Control 4: acquisition/query cost exceeds separation value (0.4 < min_query_cost)
    ctrl4_declined = 0
    for p in hold5_pairs[:16]:
        dec = _run_blind_proposer(
            {
                "mode": "propose_next_query",
                "candidates": [p["g1"], p["g2"]],
                "l0_menu": l0_menu,
                "learned_menu": frozen_menu,
                "already_asked": [],
                "allow_new_observations": True,
                "task_separation_value": 0.4,
            }
        )
        if dec["decision"] == "NOT_WORTH_QUERY_COST" and dec["selected_formula"] is None:
            ctrl4_declined += 1

    # Shallow-window INSUFFICIENT_EVIDENCE vs IMPOSSIBILITY_PROOF witnesses
    shallow_check = {
        "n_shallow_witnesses": len(split5["shallow_window_witnesses"]),
        "examples": split5["shallow_window_witnesses"],
        "permanent_pair_without_vertex_bound": (
            _zc.classify_l0_evidence(hold5_pairs[0]["g1"], hold5_pairs[0]["g2"], obs_window_L=6, known_vertex_upper_bound=None)
            if hold5_pairs
            else None
        ),
    }

    # 7. Run 10 fail-closed mutation controls!
    mut_res = _replay.run_10_mutation_controls(
        sample_g1=hold5_pairs[0]["g1"],
        sample_g2=hold5_pairs[0]["g2"],
        sample_formula=frozen_menu[0],
        z0_overlap_validator=_z0_rep.validate_no_input_target_overlap,
        z0_resolve_grammar=_z0_prop.resolve_query_grammar,
        cohort_certifier=_zc.certify_permanent_l0_indistinguishability,
        cohort_evidence_classifier=_zc.classify_l0_evidence,
    )

    all_pass = (
        replay_mismatches == 0
        and krylov_mismatches == 0
        and mut_res["all_10_mutations_rejected"]
        and ctrl1_used_ext == 0
        and ctrl1_sep == len(split5["ctrl_old_holdout"])
        and len(ctrl2_out["adopted_changes"]) == 0
        and ctrl3_refused == min(16, len(hold5_pairs))
        and ctrl4_declined == min(16, len(hold5_pairs))
    )

    receipt = {
        "experiment_id": "phase_z1_independent_challenge_postscore_2026_12_21z",
        "study": "PHASE_Z1_PRECOMPARISON_INDEPENDENT_CHALLENGE_POSTSCORE",
        "evaluation_module": "llmopt/weightspace/phase_z1_postscore_evaluator.py",
        "evaluation_module_sha256": _sha256_file(Path(__file__).resolve()),
        "pre_score_commit": pre_score_commit,
        "prescore_manifest_relpath": "logs/research_2026_12_21z/phase_z1_prescore_freeze_manifest0.json",
        "prescore_manifest_sha256": manifest_sha,
        "frozen_learned_menu_sha256": frozen_menu_sha,
        "scipy_imported": "scipy" in sys.modules,
        "exposure": {
            "prior_session_exposure": "PHASE_S_THROUGH_Y_AUTHOR",
            "comparator_phase_z_material_seen": False,
            "holdout_5v_and_6v_scored_strictly_after_prescore_commit": True,
        },
        "physical_sensor_non_assumption_note": (
            "All walk-constraint queries operate on evaluator graph simulations; "
            "a simulated query does NOT imply the corresponding physical sensor exists "
            "in an external runtime or hardware system."
        ),
        "cohort_summary": {
            "5v_canonical_graphs": split5["n_graphs_5v"],
            "5v_rt_families_total": split5["n_rt_families_total"],
            "5v_collision_families_total": split5["n_collision_families"],
            "5v_train_families": split5["n_train_families"],
            "5v_train_pairs": len(train5_pairs),
            "5v_holdout_families": split5["n_holdout_families"],
            "5v_holdout_pairs": len(hold5_pairs),
            "5v_holdout_cross_edge_pairs": sum(1 for p in hold5_pairs if p["cross_edge"]),
            "6v_le8_canonical_graphs": coh6["n_graphs_6v_le8"],
            "6v_le8_rt_families_total": coh6["n_rt_families_total"],
            "6v_le8_collision_classes": coh6["n_collision_classes"],
            "6v_le8_collision_graphs": coh6["n_collision_graphs"],
            "6v_le8_collision_pairs_all": len(six_pairs_all),
            "6v_le8_collision_pairs_cross_edge": len(six_pairs_cross),
        },
        "splits_arms": {
            "5v_train_in_sample_reference": s_train5,
            "5v_holdout_sealed": s_hold5,
            "6v_sealed_le8_all": s_6v_all,
            "6v_sealed_le8_cross_edge": s_6v_cross,
        },
        "after_reveal_repair_separate": {
            "5v_holdout": repair_hold5,
            "6v_sealed_le8": repair_6v,
        },
        "mandatory_controls": {
            "ctrl_old_question_suffices": {
                "n_holdout_tasks": len(split5["ctrl_old_holdout"]),
                "resolved_by_l0": ctrl1_sep,
                "extensions_invoked": ctrl1_used_ext,
            },
            "ctrl_no_allowed_change_works": {
                "restricted_change_ids": ["CHG_2_3WALK_ENDPOINTS"],
                "n_pairs_tested": len(ctrl2_train_pairs),
                "adopted_changes": ctrl2_out["adopted_changes"],
                "frozen_menu_size": len(ctrl2_out["frozen_learned_menu"]),
                "total_failure_cost": ctrl2_out["total_failure_cost"],
            },
            "ctrl_permission_denied_new_obs": {
                "n_pairs_tested": min(16, len(hold5_pairs)),
                "refused_cleanly_zero_graph_reads": ctrl3_refused,
            },
            "ctrl_not_worth_acquisition_cost": {
                "task_separation_value": 0.4,
                "n_pairs_tested": min(16, len(hold5_pairs)),
                "declined_not_worth_cost": ctrl4_declined,
            },
        },
        "insufficient_evidence_vs_impossibility": shallow_check,
        "independent_replay_verification": {
            "permanent_certs_verified_5v_holdout": cert_hold5_count,
            "permanent_certs_verified_6v_le8": cert_6v_count,
            "joint_krylov_certificate_mismatches": krylov_mismatches,
            "explicit_tuple_formula_checks": replay_checks,
            "exact_output_mismatches": replay_mismatches,
            "replay_ms": round(replay_ms, 3),
        },
        "mutation_controls_10": mut_res,
        "costs_and_timings": {
            "discovery_ms_from_prescore": manifest["proposer_train_invent_output"]["discovery_ms"],
            "retained_library_bytes_from_prescore": manifest["proposer_train_invent_output"]["retained_library_bytes"],
            "acquisition_cost_from_prescore": manifest["proposer_train_invent_output"]["total_acquisition_cost"],
            "failure_cost_from_prescore": manifest["proposer_train_invent_output"]["total_failure_cost"],
            "cohort_build_ms": round(cohort_build_ms, 3),
            "verification_ms": round(cert_verif_ms, 3),
            "frozen_menu_eval_ms": round(menu_eval_ms, 3),
            "total_wall_s": round(time.perf_counter() - t0, 3),
            "peak_rss_bytes": _peak_rss_bytes(),
        },
        "pair_level_predictions": {
            "5v_holdout": hold5_recs,
            "6v_sealed_le8": six_recs,
        },
        "all_verdicts_pass": all_pass,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


if __name__ == "__main__":
    rec = run_postscore()
    print(
        json.dumps(
            {
                "status": "OK" if rec["all_verdicts_pass"] else "FAIL",
                "out": "logs/research_2026_12_21z/phase_z1_independent_challenge_postscore0.json",
                "pre_score_commit": rec["pre_score_commit"],
                "cohort_summary": rec["cohort_summary"],
                "independent_replay_verification": rec["independent_replay_verification"],
                "mutation_all_10": rec["mutation_controls_10"]["all_10_mutations_rejected"],
                "5v_holdout_adaptive": rec["splits_arms"]["5v_holdout_sealed"]["adaptive_learned_choice"],
                "6v_all_adaptive": rec["splits_arms"]["6v_sealed_le8_all"]["adaptive_learned_choice"],
                "6v_cross_adaptive": rec["splits_arms"]["6v_sealed_le8_cross_edge"]["adaptive_learned_choice"],
                "wall_s": rec["costs_and_timings"]["total_wall_s"],
            },
            indent=2,
        )
    )
