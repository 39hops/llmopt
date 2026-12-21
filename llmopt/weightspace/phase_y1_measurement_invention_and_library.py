"""Phase Y1: Can Search Invent Its Own Measurements?

Runs `llmopt/weightspace/phase_y1_blind_library_inventor.py` strictly under
`python3 -I` with stripped `env={"PATH": "/usr/bin:/bin"}`.

Compares 6 arms across 4 domains (irregular graphs, heterogeneous queues,
asynchronous rings, nonlinear discrete systems):
  1. `weak_base`
  2. `enriched_supplied`
  3. `frozen_learned_library` (libraries invented on train tasks, frozen before transfer!)
  4. `shuffled_library` (same AST budget, scrambled/mismatched primitive templates)
  5. `extra_budget_base` (2x evaluation budget on weak base grammar)
  6. `learned_plus_reserved` (frozen learned library + 30% reserved base-language budget)

Plus individual & joint primitive ablations, distinguishing frozen-program reuse
from rerunning a search procedure, and reporting exact solves, false transfers,
abstentions, program AST bytes, library charged bytes, search time, and total cost.
No `scipy` imported (`"scipy_imported": false`).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import resource
import subprocess
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
INVENTOR_PATH = REPO_ROOT / "llmopt" / "weightspace" / "phase_y1_blind_library_inventor.py"
OUT_PATH = REPO_ROOT / "logs" / "research_2026_12_21y" / "phase_y1_measurement_invention_and_library0.json"


def _peak_rss_bytes() -> int:
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(ru) if sys.platform == "darwin" else int(ru) * 1024


def _run_inventor(req: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter_ns()
    proc = subprocess.run(
        [sys.executable, "-I", str(INVENTOR_PATH)],
        input=json.dumps(req),
        capture_output=True,
        text=True,
        env={"PATH": "/usr/bin:/bin"},
        timeout=15.0,
    )
    wall_ms = (time.perf_counter_ns() - t0) / 1e6
    if proc.returncode != 0:
        raise RuntimeError(f"Y1 inventor failed: {proc.stderr[:400]}")
    out = json.loads(proc.stdout)
    out["subprocess_wall_ms"] = round(wall_ms, 3)
    return out


def _make_domain_tasks() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build 4 domain train tasks (for library invention) + 8 fresh held-out transfer tasks."""
    def _two_step(y0: int, y1: int, c0: int, c1: int, h: int) -> int:
        if h == 0:
            return y0
        if h == 1:
            return y1
        for _ in range(h - 1):
            y0, y1 = y1, c1 * y1 + c0 * y0
        return y1

    def _queue(x0: int, drain: int, inflow: int, h: int) -> int:
        x = x0
        for _ in range(h):
            x = max(0, x - drain) + inflow
        return x

    def _ring(x0: int, step: int, M: int, h: int) -> int:
        x = x0
        for _ in range(h):
            x = (x + step) % M
        return x

    def _nl(x0: int, b: int, c: int, M: int, h: int) -> int:
        x = x0
        for _ in range(h):
            x = (x * x + b * x + c) % M
        return x

    train_tasks = [
        {
            "task_id": "tr_graph_fib",
            "domain": "irregular_graph",
            "examples": [{"input": {"y0": 1, "y1": 1}, "h": h, "output": _two_step(1, 1, 1, 1, h)} for h in (2, 4, 6, 7)],
            "queries": [],
        },
        {
            "task_id": "tr_queue_d2_i1",
            "domain": "heterogeneous_queue",
            "examples": [{"input": {"x0": x0}, "h": h, "output": _queue(x0, 2, 1, h)} for x0, h in ((1, 1), (3, 2), (5, 2), (0, 3))],
            "queries": [],
        },
        {
            "task_id": "tr_ring_s2_m11",
            "domain": "asynchronous_ring",
            "examples": [{"input": {"x0": x0, "M": 11}, "h": h, "output": _ring(x0, 2, 11, h)} for x0, h in ((3, 5), (9, 2), (1, 7), (10, 1))],
            "queries": [],
        },
        {
            "task_id": "tr_nl_q1_m13",
            "domain": "nonlinear_discrete",
            "examples": [{"input": {"x0": x0, "M": 13}, "h": h, "output": _nl(x0, 0, 1, 13, h)} for x0, h in ((2, 1), (2, 2), (5, 2), (1, 3))],
            "queries": [],
        },
    ]

    # Held-out transfer tasks (new parameters, new moduli M, unseen horizons!)
    test_tasks = [
        {
            "task_id": "te_graph_c21",
            "domain": "irregular_graph",
            "examples": [{"input": {"y0": 1, "y1": 2}, "h": h, "output": _two_step(1, 2, 2, 1, h)} for h in (2, 3, 5, 6)],
            "queries": [{"input": {"y0": 1, "y1": 2}, "h": h} for h in (7, 9, 12)],
            "truth": [_two_step(1, 2, 2, 1, h) for h in (7, 9, 12)],
        },
        {
            "task_id": "te_graph_c12",
            "domain": "irregular_graph",
            "examples": [{"input": {"y0": 0, "y1": 1}, "h": h, "output": _two_step(0, 1, 1, 2, h)} for h in (2, 4, 5, 7)],
            "queries": [{"input": {"y0": 0, "y1": 1}, "h": h} for h in (8, 10, 11)],
            "truth": [_two_step(0, 1, 1, 2, h) for h in (8, 10, 11)],
        },
        {
            "task_id": "te_queue_d3_i1",
            "domain": "heterogeneous_queue",
            "examples": [{"input": {"x0": x0}, "h": h, "output": _queue(x0, 3, 1, h)} for x0, h in ((2, 1), (4, 2), (7, 2), (0, 2))],
            "queries": [{"input": {"x0": x0}, "h": h} for x0, h in ((5, 4), (10, 3), (1, 5))],
            "truth": [_queue(x0, 3, 1, h) for x0, h in ((5, 4), (10, 3), (1, 5))],
        },
        {
            "task_id": "te_queue_d1_i0",
            "domain": "heterogeneous_queue",
            "examples": [{"input": {"x0": x0}, "h": h, "output": _queue(x0, 1, 0, h)} for x0, h in ((1, 2), (4, 2), (2, 1), (0, 3))],
            "queries": [{"input": {"x0": x0}, "h": h} for x0, h in ((6, 3), (2, 5), (9, 4))],
            "truth": [_queue(x0, 1, 0, h) for x0, h in ((6, 3), (2, 5), (9, 4))],
        },
        {
            "task_id": "te_ring_s3_m17",
            "domain": "asynchronous_ring",
            "examples": [{"input": {"x0": x0, "M": 17}, "h": h, "output": _ring(x0, 3, 17, h)} for x0, h in ((15, 2), (4, 5), (10, 4), (0, 6))],
            "queries": [{"input": {"x0": x0, "M": 17}, "h": h} for x0, h in ((16, 7), (8, 12), (2, 20))],
            "truth": [_ring(x0, 3, 17, h) for x0, h in ((16, 7), (8, 12), (2, 20))],
        },
        {
            "task_id": "te_ring_sm1_m19",
            "domain": "asynchronous_ring",
            "examples": [{"input": {"x0": x0, "M": 19}, "h": h, "output": _ring(x0, -1, 19, h)} for x0, h in ((0, 1), (1, 3), (5, 2), (18, 2))],
            "queries": [{"input": {"x0": x0, "M": 19}, "h": h} for x0, h in ((2, 5), (0, 11), (10, 15))],
            "truth": [_ring(x0, -1, 19, h) for x0, h in ((2, 5), (0, 11), (10, 15))],
        },
        {
            "task_id": "te_nl_b1_c2_m17",
            "domain": "nonlinear_discrete",
            "examples": [{"input": {"x0": x0, "M": 17}, "h": h, "output": _nl(x0, 1, 2, 17, h)} for x0, h in ((2, 1), (2, 2), (3, 2), (5, 1))],
            "queries": [{"input": {"x0": x0, "M": 17}, "h": h} for x0, h in ((4, 3), (6, 4), (1, 5))],
            "truth": [_nl(x0, 1, 2, 17, h) for x0, h in ((4, 3), (6, 4), (1, 5))],
        },
        {
            "task_id": "te_linear_base_only",
            "domain": "irregular_graph",
            "examples": [{"input": {"x0": x0}, "h": h, "output": x0 + 2 * h} for x0, h in ((1, 3), (4, 2), (0, 5), (7, 1))],
            "queries": [{"input": {"x0": x0}, "h": h} for x0, h in ((10, 4), (3, 9), (0, 20))],
            "truth": [x0 + 2 * h for x0, h in ((10, 4), (3, 9), (0, 20))],
        },
    ]
    return train_tasks, test_tasks


def run_phase_y1() -> dict[str, Any]:
    t0 = time.perf_counter()
    train_tasks, test_tasks = _make_domain_tasks()

    # Phase 1: Learn & FREEZE library on train tasks (charging discovery cost!)
    frozen_library: dict[str, dict[str, Any]] = {}
    invention_log = []
    total_inv_evals = 0
    total_inv_ms = 0.0
    for tt in train_tasks:
        res = _run_inventor({"arm": "weak_base", "budget_evals": 60, "allow_invention": True, "library": frozen_library, "examples": tt["examples"], "queries": []})
        total_inv_evals += res["evals_used"]
        total_inv_ms += res["search_ms"]
        for k, v in res["invented_primitives"].items():
            frozen_library[k] = v
        invention_log.append({"train_task": tt["task_id"], "solved": res["solved"], "invented": list(res["invented_primitives"].keys()), "evals": res["evals_used"]})

    # Construct shuffled/mismatched control library (same key names & AST bytes, scrambled templates!)
    names = sorted(frozen_library.keys())
    shifted = names[1:] + names[:1]
    shuffled_library = {names[i]: {"template": frozen_library[shifted[i]]["template"], "def_bytes": frozen_library[shifted[i]]["def_bytes"]} for i in range(len(names))}

    # Phase 2: Evaluate all 6 arms on held-out transfer tasks (NO invention allowed during transfer!)
    arms = [
        ("weak_base", {}, 60),
        ("enriched_supplied", {}, 60),
        ("frozen_learned_library", frozen_library, 60),
        ("shuffled_library", shuffled_library, 60),
        ("extra_budget_base", {}, 120),
        ("learned_plus_reserved", frozen_library, 60),
    ]
    arm_results: dict[str, Any] = {}
    for arm_name, lib, bud in arms:
        exact_solves = 0
        false_transfers = 0
        abstentions = 0
        total_evals = 0
        total_prog_bytes = 0
        total_lib_bytes = 0
        total_search_ms = 0.0
        rows = []
        for tt in test_tasks:
            res = _run_inventor({"arm": arm_name, "budget_evals": bud, "allow_invention": False, "library": lib, "examples": tt["examples"], "queries": tt["queries"]})
            total_evals += res["evals_used"]
            total_search_ms += res["search_ms"]
            total_prog_bytes += res["program_ast_bytes"]
            total_lib_bytes = res["library_charged_bytes"]
            if not res["solved"]:
                abstentions += 1
                outcome = "ABSTAIN"
            elif res["predictions"] == tt["truth"]:
                exact_solves += 1
                outcome = "EXACT"
            else:
                false_transfers += 1
                outcome = "FALSE_TRANSFER"
            rows.append({"task_id": tt["task_id"], "outcome": outcome, "evals": res["evals_used"], "prog_bytes": res["program_ast_bytes"], "search_ms": res["search_ms"]})
        arm_results[arm_name] = {
            "exact_solves": exact_solves,
            "false_transfers": false_transfers,
            "abstentions": abstentions,
            "total_tasks": len(test_tasks),
            "total_evals": total_evals,
            "total_prog_ast_bytes": total_prog_bytes,
            "library_charged_bytes": total_lib_bytes,
            "total_search_ms": round(total_search_ms, 4),
            "charged_upfront_invention_evals": total_inv_evals if "learned" in arm_name else 0,
            "tasks": rows,
        }

    # Phase 3: Individual & joint primitive ablations on frozen_learned_library
    ablations: dict[str, Any] = {}
    for drop_name in list(frozen_library.keys()) + ["ALL_DROPPED"]:
        if drop_name == "ALL_DROPPED":
            sub_lib: dict[str, dict[str, Any]] = {}
        else:
            sub_lib = {k: v for k, v in frozen_library.items() if k != drop_name}
        sol = 0
        for tt in test_tasks:
            res = _run_inventor({"arm": "frozen_learned_library", "budget_evals": 60, "allow_invention": False, "library": sub_lib, "examples": tt["examples"], "queries": tt["queries"]})
            if res["solved"] and res["predictions"] == tt["truth"]:
                sol += 1
        ablations[f"drop_{drop_name}"] = {"exact_solves": sol, "delta_vs_full": sol - arm_results["frozen_learned_library"]["exact_solves"]}

    receipt = {
        "study": "PHASE_Y1_MEASUREMENT_INVENTION_AND_LIBRARY",
        "scipy_imported": "scipy" in sys.modules,
        "blind_isolation": {"mode": "python3 -I", "inventor_sha256": hashlib.sha256(INVENTOR_PATH.read_bytes()).hexdigest()},
        "invention_phase_train": {
            "tasks": invention_log,
            "frozen_library_names": sorted(frozen_library.keys()),
            "frozen_library_bytes": sum(v["def_bytes"] for v in frozen_library.values()),
            "total_invention_evals": total_inv_evals,
            "total_invention_search_ms": round(total_inv_ms, 4),
        },
        "transfer_six_arms": arm_results,
        "primitive_ablations": ablations,
        "wall_seconds": round(time.perf_counter() - t0, 3),
        "peak_rss_bytes": _peak_rss_bytes(),
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


if __name__ == "__main__":
    rec = run_phase_y1()
    print(json.dumps({"status": "OK", "out": str(OUT_PATH), "arms": {k: (v["exact_solves"], v["false_transfers"], v["abstentions"], v["total_evals"]) for k, v in rec["transfer_six_arms"].items()}, "wall_s": rec["wall_seconds"]}, indent=2))
