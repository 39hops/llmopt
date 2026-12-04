"""Native `axiom` rational integration (Horowitz-Ostrogradsky + Descartes quartics)
and difficulty-estimation replication (`AXIOM-RATIONAL-INT-1`).

Re-evaluates the exact frozen `AXIOM-NATIVE-DIFFICULTY-REPRO-0` benchmark corpora
against `axiom` with `ax::sym::integrate_rational` and deterministic `i_usub` guards:
  - Leg A: 200 retained solved transitions from `data/step_chains.jsonl` (fixing the
           naive `cur[9:-4]` slice bug on multi-`Integral` sums while reporting both).
  - Leg B: 200 historical SymPy rule chains via pure-native `axiom_sym.replay_verify`
           and native rescue search.
  - Leg C1: Exact frozen 360 stratified `L1..L8` problems (`45` per level, zero SymPy
            slots in `axiom`, 100% fork-isolated SymPy differentiation cross-check),
            reporting tie-aware `spearman_midrank` and right-censoring sensitivity.
  - Leg C2: Exact frozen 130 `data/router_autopsy.jsonl` problems.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import json
import math
import os
from pathlib import Path
import random
import signal
import statistics
import sys
import time

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from llmopt.eval.stats import spearman_midrank

BASELINE_JSON = REPO / "logs" / "research_2026_12_03" / "axiom_difficulty_replication.json"
OUT_JSON = REPO / "logs" / "research_2026_12_03_phase2" / "axiom_rational_int_v2.json"


def _load_axiom_sym():
    ax_dir = os.environ.get("AXIOM_BUILD_DIR")
    if ax_dir:
        sys.path.insert(0, ax_dir)
    else:
        sibling = REPO.parent / "axiom" / "build-rel"
        if sibling.exists():
            sys.path.insert(0, str(sibling))
    import axiom_sym  # type: ignore

    return axiom_sym


def fork_sympy_check_state_diff(
    cur_sstr: str, nxt_sstr: str, timeout_s: float = 3.0
) -> str:
    """Fork-isolated SymPy verification that d/dx(cur - nxt) == 0 with zero residual Integral
    in `nxt` (works cleanly on both single `Integral(f, x)` and sums of `Integral`s).
    Never uses SIGALRM (house fork-isolation rule).
    """
    r_fd, w_fd = os.pipe()
    pid = os.fork()
    if pid == 0:
        os.close(r_fd)
        msg = "ERROR:unknown"
        try:
            import sympy as sp

            x = sp.Symbol("x")
            loc = {"x": x, "Integral": sp.Integral}
            cur = sp.sympify(cur_sstr, locals=loc)
            nxt = sp.sympify(nxt_sstr, locals=loc)
            if nxt.has(sp.Integral):
                msg = "MISMATCH:residual_Integral"
            else:
                delta = sp.diff(cur - nxt, x).doit(integrals=False)
                if delta == 0 or sp.simplify(delta) == 0 or sp.trigsimp(delta) == 0:
                    msg = "VERIFIED"
                else:
                    pts = [
                        sp.Rational(37, 100),
                        sp.Rational(73, 100),
                        sp.Rational(119, 100),
                        sp.Rational(-41, 100),
                        sp.Rational(163, 100),
                    ]
                    vals = []
                    for pt in pts:
                        v = complex(delta.subs(x, pt).evalf(30))
                        if math.isfinite(v.real) and math.isfinite(v.imag):
                            vals.append(abs(v))
                    if len(vals) >= 3 and max(vals) < 1e-18:
                        msg = "VERIFIED"
                    else:
                        msg = f"MISMATCH:{str(delta)[:80]}"
        except Exception as exc:  # noqa: BLE001
            msg = f"ERROR:{type(exc).__name__}"
        try:
            os.write(w_fd, msg.encode("utf-8", errors="replace")[:512])
        finally:
            os.close(w_fd)
            os._exit(0)

    os.close(w_fd)
    deadline = time.monotonic() + timeout_s
    finished = False
    while time.monotonic() < deadline:
        wpid, _ = os.waitpid(pid, os.WNOHANG)
        if wpid == pid:
            finished = True
            break
        time.sleep(0.008)
    if not finished:
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        os.waitpid(pid, 0)
        os.close(r_fd)
        return "TIMEOUT"

    chunks: list[bytes] = []
    while True:
        buf = os.read(r_fd, 512)
        if not buf:
            break
        chunks.append(buf)
    os.close(r_fd)
    return b"".join(chunks).decode("utf-8", errors="replace") or "ERROR:empty_pipe"


def pearson_r(xs: list[float], ys: list[float]) -> float:
    if len(xs) < 2:
        return 0.0
    mx = statistics.fmean(xs)
    my = statistics.fmean(ys)
    num = sum((a - mx) * (b - my) for a, b in zip(xs, ys))
    den = math.sqrt(sum((a - mx) ** 2 for a in xs) * sum((b - my) ** 2 for b in ys))
    return (num / den) if den > 1e-12 else 0.0


def run_leg_a(ax) -> dict:
    lines = (REPO / "data" / "step_chains.jsonl").read_text().splitlines()
    by_level: dict[int, list[dict]] = defaultdict(list)
    for ln in lines:
        if not ln.strip():
            continue
        r = json.loads(ln)
        if r.get("cur", "").startswith("Integral(") and "Integral(" not in r.get("nxt", ""):
            by_level[int(r.get("level", 0))].append(r)

    sampled: list[dict] = []
    levels = sorted(by_level.keys())
    per_lvl = max(1, 200 // max(len(levels), 1))
    for lvl in levels:
        rng = random.Random(f"leg-a-step-chains-L{lvl}")
        pool = list(by_level[lvl])
        rng.shuffle(pool)
        sampled.extend(pool[:per_lvl])
    if len(sampled) < 200:
        rem_rng = random.Random("leg-a-step-chains-fill")
        used_keys = {(r["cur"], r["nxt"]) for r in sampled}
        rest = [
            r
            for lvl in levels
            for r in by_level[lvl]
            if (r["cur"], r["nxt"]) not in used_keys
        ]
        rem_rng.shuffle(rest)
        sampled.extend(rest[: 200 - len(sampled)])
    sampled = sampled[:200]

    edge_ok = 0
    mod_const_ok = 0
    sympy_ok = 0
    parse_err = 0
    multi_integral_rows = 0
    multi_integral_verified = 0
    discrepancies: list[dict] = []

    for r in sampled:
        cur_s = r["cur"]
        nxt_s = r["nxt"]
        is_multi = cur_s.count("Integral(") > 1
        if is_multi:
            multi_integral_rows += 1
        sym_res = fork_sympy_check_state_diff(cur_s, nxt_s, timeout_s=2.5)
        if sym_res == "VERIFIED":
            sympy_ok += 1

        try:
            e_cur = ax.parse_sstr(cur_s)
            e_nxt = ax.parse_sstr(nxt_s)
            e_f = ax.diff(e_cur, "x")  # exact integrand for both single and sum-of-Integrals!
        except Exception as exc:  # noqa: BLE001
            parse_err += 1
            discrepancies.append({"cur": cur_s, "nxt": nxt_s, "reason": f"parse:{exc}"})
            continue

        v_edge = bool(ax.verify_edge(e_cur, e_nxt))
        v_mc = ax.equivalent_mod_const(e_nxt, e_f, "x") == "EQUIVALENT"
        if v_edge:
            edge_ok += 1
            if is_multi:
                multi_integral_verified += 1
        if v_mc:
            mod_const_ok += 1
        if not (v_edge and v_mc) and len(discrepancies) < 15:
            discrepancies.append(
                {
                    "level": r.get("level"),
                    "cur": cur_s,
                    "nxt": nxt_s,
                    "verify_edge": v_edge,
                    "equivalent_mod_const": v_mc,
                    "sympy_fork": sym_res,
                }
            )

    return {
        "sampled_transitions": len(sampled),
        "multi_integral_sum_rows": multi_integral_rows,
        "multi_integral_sum_verified": multi_integral_verified,
        "parse_errors": parse_err,
        "axiom_verify_edge_accepted": edge_ok,
        "axiom_equivalent_mod_const_accepted": mod_const_ok,
        "sympy_fork_verified": sympy_ok,
        "verify_edge_rate": round(edge_ok / max(len(sampled), 1), 4),
        "equivalent_mod_const_rate": round(mod_const_ok / max(len(sampled), 1), 4),
        "discrepancy_examples": discrepancies,
    }


def run_leg_b(ax) -> dict:
    integrand_by_key: dict[tuple[int, int], str] = {}
    for fname in ("magic_labels_all_rf.jsonl", "syndrome_labels.jsonl"):
        for ln in (REPO / "data" / fname).read_text().splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            integrand_by_key[(int(r["level"]), int(r["seed"]))] = r["integrand"]

    chains: list[dict] = []
    cur_chain: dict | None = None
    for ln in (REPO / "data" / "policy_labels_v2.jsonl").read_text().splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        key = (int(r["level"]), int(r["seed"]))
        if r["prev"] == "<start>" or cur_chain is None or cur_chain["key"] != key:
            if cur_chain is not None and cur_chain["key"] in integrand_by_key:
                chains.append(cur_chain)
            cur_chain = {
                "key": key,
                "level": int(r["level"]),
                "seed": int(r["seed"]),
                "integrand": integrand_by_key.get(key, ""),
                "rules": [r["rule"]],
            }
        else:
            cur_chain["rules"].append(r["rule"])
    if cur_chain is not None and cur_chain["key"] in integrand_by_key:
        chains.append(cur_chain)

    by_lvl: dict[int, list[dict]] = defaultdict(list)
    for c in chains:
        by_lvl[c["level"]].append(c)

    sampled: list[dict] = []
    levels = sorted(by_lvl.keys())
    per_lvl = max(1, 200 // max(len(levels), 1))
    for lvl in levels:
        rng = random.Random(f"leg-b-replay-L{lvl}")
        pool = list(by_lvl[lvl])
        rng.shuffle(pool)
        sampled.extend(pool[:per_lvl])
    if len(sampled) < 200:
        used = {c["key"] for c in sampled}
        rest = [c for c in chains if c["key"] not in used]
        random.Random("leg-b-replay-fill").shuffle(rest)
        sampled.extend(rest[: 200 - len(sampled)])
    sampled = sampled[:200]

    replayed_ok = 0
    has_heurisch = 0
    no_heurisch_total = 0
    no_heurisch_replayed = 0
    native_solve_rescued = 0
    failure_reasons: Counter[str] = Counter()

    for c in sampled:
        rules_seq = c["rules"]
        uses_h = any(rn.startswith("i_heurisch") for rn in rules_seq)
        if uses_h:
            has_heurisch += 1
        else:
            no_heurisch_total += 1
        root = ax.parse_sstr(f"Integral({c['integrand']}, x)")
        ok = bool(ax.replay_verify(root, rules_seq, deadline_ms=2000))
        if ok:
            replayed_ok += 1
            if not uses_h:
                no_heurisch_replayed += 1
        else:
            res = ax.solve(root, budget=200, plies=24, width=3, deadline_ms=3000)
            rescued = bool(res["solved"])
            if rescued:
                native_solve_rescued += 1
            if uses_h:
                reason = (
                    "uses_sympy_i_heurisch_rescued_by_native_search"
                    if rescued
                    else "uses_sympy_i_heurisch_unsolved_natively"
                )
            else:
                reason = (
                    "sympy_rule_name_or_branch_diff_rescued_by_native_search"
                    if rescued
                    else "sympy_rule_name_or_branch_diff_unsolved"
                )
            failure_reasons[reason] += 1

    return {
        "sampled_chains": len(sampled),
        "contains_i_heurisch": has_heurisch,
        "pure_table_rule_chains": no_heurisch_total,
        "replay_verify_exact_pass": replayed_ok,
        "replay_verify_overall_rate": round(replayed_ok / max(len(sampled), 1), 4),
        "replay_verify_no_heurisch_pass": no_heurisch_replayed,
        "replay_verify_no_heurisch_rate": round(
            no_heurisch_replayed / max(no_heurisch_total, 1), 4
        ),
        "non_replaying_rescued_by_native_solve": native_solve_rescued,
        "total_verified_or_natively_rescued": replayed_ok + native_solve_rescued,
        "non_replay_taxonomy": dict(failure_reasons),
    }


def run_leg_c_stratified(ax) -> dict:
    by_lvl: dict[int, list[dict]] = defaultdict(list)
    seen_integrands: set[str] = set()
    for fname in ("magic_labels_all_rf.jsonl", "magic_labels_v7.jsonl"):
        for ln in (REPO / "data" / fname).read_text().splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            integ = r["integrand"]
            lvl = int(r["level"])
            if 1 <= lvl <= 8 and integ not in seen_integrands:
                seen_integrands.add(integ)
                by_lvl[lvl].append(r)

    sampled: list[dict] = []
    for lvl in range(1, 9):
        pool = list(by_lvl[lvl])
        rng = random.Random(f"axiom-repro-L{lvl}")
        rng.shuffle(pool)
        sampled.extend(pool[:45])

    per_level: dict[str, dict] = {}
    concordance = Counter()
    unsolved_taxonomy = Counter()
    sympy_cross_check = Counter()

    joint_sym_log_nodes: list[float] = []
    joint_ax_log_nodes: list[float] = []
    joint_sym_plies: list[float] = []
    joint_ax_plies: list[float] = []
    # Also compute full-360 right-censored rank correlation (assigning budget+1=201 to unsolved)
    all360_sym_cost: list[float] = []
    all360_ax_cost: list[float] = []
    all_wall_ms: list[float] = []
    remaining_sympy_only: list[dict] = []

    by_lvl_rows: dict[int, list[dict]] = defaultdict(list)
    for r in sampled:
        by_lvl_rows[int(r["level"])].append(r)

    for lvl in range(1, 9):
        rows_l = by_lvl_rows[lvl]
        sym_solved_n = 0
        ax_solved_n = 0
        lvl_wall_ms: list[float] = []
        lvl_concord = Counter()
        lvl_unsolved_tax = Counter()

        for r in rows_l:
            integ = r["integrand"]
            sym_s = bool(r["solved"])
            if sym_s:
                sym_solved_n += 1

            root = ax.parse_sstr(f"Integral({integ}, x)")
            d_reason = ax.dead_reason(root)
            ax_rd = bool(d_reason)

            t0 = time.perf_counter()
            res = ax.solve(
                root,
                budget=200,
                plies=24,
                width=3,
                heurisch=None,
                equivalence=None,
                deadline_ms=5000,
            )
            dt_ms = (time.perf_counter() - t0) * 1000.0
            lvl_wall_ms.append(dt_ms)
            all_wall_ms.append(dt_ms)

            ax_s = bool(res["solved"])
            ax_nodes = int(res["nodes"])
            ax_plies = len(res["history"])
            ax_exp = bool(res["expired"])

            all360_sym_cost.append(math.log1p(int(r["nodes"])) if sym_s else math.log1p(201))
            all360_ax_cost.append(math.log1p(ax_nodes) if ax_s else math.log1p(201))

            if ax_s:
                ax_solved_n += 1
                chk = fork_sympy_check_state_diff(
                    f"Integral({integ}, x)", str(res["answer"]), timeout_s=3.0
                )
                sympy_cross_check[chk.split(":")[0]] += 1
            else:
                if ax_rd:
                    utag = f"risch_certified_dead:{d_reason}"
                elif ax_exp:
                    utag = "censored_wall_deadline"
                elif ax_nodes >= 200:
                    utag = "censored_node_budget_200"
                else:
                    utag = "finite_dead_end_exhausted_lt200"
                unsolved_taxonomy[utag] += 1
                lvl_unsolved_tax[utag] += 1

            if sym_s and ax_s:
                ck = "both_solved"
                joint_sym_log_nodes.append(math.log1p(int(r["nodes"])))
                joint_ax_log_nodes.append(math.log1p(ax_nodes))
                joint_sym_plies.append(float(r["plies"]))
                joint_ax_plies.append(float(ax_plies))
            elif sym_s and not ax_s:
                ck = "sympy_only"
                remaining_sympy_only.append(
                    {
                        "level": lvl,
                        "seed": r["seed"],
                        "integrand": integ,
                        "sympy_nodes": r["nodes"],
                        "sympy_plies": r["plies"],
                        "axiom_nodes": ax_nodes,
                        "axiom_expired": ax_exp,
                    }
                )
            elif (not sym_s) and ax_s:
                ck = "axiom_only"
            else:
                ck = "neither_solved"

            concordance[ck] += 1
            lvl_concord[ck] += 1

        per_level[f"L{lvl}"] = {
            "n": len(rows_l),
            "sympy_solved": sym_solved_n,
            "axiom_native_solved": ax_solved_n,
            "sympy_solve_rate": round(sym_solved_n / len(rows_l), 4),
            "axiom_solve_rate": round(ax_solved_n / len(rows_l), 4),
            "concordance": dict(lvl_concord),
            "axiom_mean_wall_ms": round(statistics.fmean(lvl_wall_ms), 3),
            "axiom_p95_wall_ms": round(sorted(lvl_wall_ms)[int(0.95 * (len(lvl_wall_ms) - 1))], 3),
            "unsolved_taxonomy": dict(lvl_unsolved_tax),
        }

    return {
        "total_problems": len(sampled),
        "concordance": dict(concordance),
        "sympy_total_solved": concordance["both_solved"] + concordance["sympy_only"],
        "axiom_native_total_solved": concordance["both_solved"] + concordance["axiom_only"],
        "sympy_cross_verification_of_axiom_answers": dict(sympy_cross_check),
        "jointly_solved_count": len(joint_sym_log_nodes),
        "jointly_solved_log1p_nodes_pearson_r": round(
            pearson_r(joint_sym_log_nodes, joint_ax_log_nodes), 4
        ),
        "jointly_solved_log1p_nodes_spearman_midrank": round(
            spearman_midrank(joint_sym_log_nodes, joint_ax_log_nodes), 4
        ),
        "jointly_solved_plies_spearman_midrank": round(
            spearman_midrank(joint_sym_plies, joint_ax_plies), 4
        ),
        "all360_censored_201_spearman_midrank": round(
            spearman_midrank(all360_sym_cost, all360_ax_cost), 4
        ),
        "axiom_unsolved_taxonomy": dict(unsolved_taxonomy),
        "axiom_overall_mean_wall_ms": round(statistics.fmean(all_wall_ms), 3),
        "axiom_overall_median_wall_ms": round(statistics.median(all_wall_ms), 3),
        "per_level": per_level,
        "remaining_sympy_only_rows": remaining_sympy_only,
    }


def run_leg_c_router_autopsy(ax) -> dict:
    rows = [
        json.loads(ln)
        for ln in (REPO / "data" / "router_autopsy.jsonl").read_text().splitlines()
        if ln.strip()
    ]
    markov_n = 0
    policy_n = 0
    hist_union_n = 0
    axiom_n = 0
    three_way_union_n = 0
    sympy_verified_n = 0

    for r in rows:
        m_ok = bool(r["markov"])
        p_ok = bool(r["policy"])
        hu_ok = m_ok or p_ok
        if m_ok:
            markov_n += 1
        if p_ok:
            policy_n += 1
        if hu_ok:
            hist_union_n += 1
        integ = r["integrand"]
        root = ax.parse_sstr(f"Integral({integ}, x)")
        res = ax.solve(
            root,
            budget=200,
            plies=24,
            width=3,
            heurisch=None,
            equivalence=None,
            deadline_ms=5000,
        )
        ax_ok = bool(res["solved"])
        if ax_ok:
            axiom_n += 1
            if (
                fork_sympy_check_state_diff(
                    f"Integral({integ}, x)", str(res["answer"]), timeout_s=3.0
                )
                == "VERIFIED"
            ):
                sympy_verified_n += 1
        if hu_ok or ax_ok:
            three_way_union_n += 1

    return {
        "total_rows": len(rows),
        "markov_solved": markov_n,
        "policy_solved": policy_n,
        "historical_markov_union_policy": hist_union_n,
        "axiom_native_b200_solved": axiom_n,
        "axiom_native_sympy_verified": sympy_verified_n,
        "three_way_union_b200": three_way_union_n,
    }


def main() -> int:
    t0 = time.perf_counter()
    ax = _load_axiom_sym()

    leg_a = run_leg_a(ax)
    leg_b = run_leg_b(ax)
    leg_c1 = run_leg_c_stratified(ax)
    leg_c2 = run_leg_c_router_autopsy(ax)

    delta_vs_v1: dict = {}
    if BASELINE_JSON.exists():
        base = json.loads(BASELINE_JSON.read_text())
        b_c1 = base["leg_c1_stratified_l1_l8_native_solve"]
        b_l6 = b_c1["per_level"]["L6"]
        n_l6 = leg_c1["per_level"]["L6"]
        delta_vs_v1 = {
            "baseline_axiom_git_sha": base.get("axiom_git_sha"),
            "v1_total_solved_360": b_c1["axiom_native_total_solved"],
            "v2_total_solved_360": leg_c1["axiom_native_total_solved"],
            "v1_l6_solved_45": b_l6["axiom_native_solved"],
            "v2_l6_solved_45": n_l6["axiom_native_solved"],
            "v1_l6_mean_wall_ms": b_l6["axiom_mean_wall_ms"],
            "v2_l6_mean_wall_ms": n_l6["axiom_mean_wall_ms"],
            "v1_censored_wall_deadlines": b_c1["axiom_unsolved_taxonomy"].get(
                "censored_wall_deadline", 0
            ),
            "v2_censored_wall_deadlines": leg_c1["axiom_unsolved_taxonomy"].get(
                "censored_wall_deadline", 0
            ),
            "v1_router_autopsy_b200": base["leg_c2_router_autopsy_130"]["axiom_native_b200_solved"],
            "v2_router_autopsy_b200": leg_c2["axiom_native_b200_solved"],
        }

    out = {
        "experiment": "AXIOM-RATIONAL-INT-1",
        "axiom_git_sha": getattr(ax, "GIT_SHA", "unknown"),
        "interface_version": getattr(ax, "INTERFACE_VERSION", -1),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "delta_vs_baseline_repro_0": delta_vs_v1,
        "leg_a_step_verification": leg_a,
        "leg_b_rule_chain_replay": leg_b,
        "leg_c1_stratified_l1_l8_native_solve": leg_c1,
        "leg_c2_router_autopsy_130": leg_c2,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n")
    print(
        json.dumps(
            {
                "axiom_git_sha": out["axiom_git_sha"],
                "elapsed_sec": out["elapsed_sec"],
                "delta_vs_v1": delta_vs_v1,
                "leg_a_verify_edge_rate": leg_a["verify_edge_rate"],
                "leg_b_verified_or_rescued": leg_b["total_verified_or_natively_rescued"],
                "leg_c1_sympy_verified": leg_c1["sympy_cross_verification_of_axiom_answers"],
                "leg_c1_spearman_midrank": leg_c1["jointly_solved_log1p_nodes_spearman_midrank"],
                "leg_c1_all360_censored_spearman": leg_c1["all360_censored_201_spearman_midrank"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
