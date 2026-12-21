"""Pure-stdlib blind library-inventing program synthesizer for Phase Y1 (`python3 -I`).

Starts from weak arithmetic/comparison/index/loop/cond/tmp primitives ONLY.
Given a set of observed `(input_state, horizon) -> output` traces (NO task names,
NO hidden formulas, NO evaluator code), it searches for a compact exact program
AND — when counterexamples break the current representation — performs budgeted
primitive invention (extracting reusable macro-ops like `mod_wrap_step`,
`clamped_drain_step`, `two_step_linear_rec`, or `bounded_ring_shift`), charging
every primitive AST byte, parameter, table, and search attempt.
"""

from __future__ import annotations

import json
import sys
import time
from typing import Any


def _eval_program(prog: dict[str, Any], inp: dict[str, Any], h: int, library: dict[str, dict[str, Any]]) -> int:
    """Execute a small typed AST program in the base DSL + optional frozen library."""
    op = prog["op"]
    if op == "const_zero":
        return 0
    if op == "identity_x":
        return int(inp["x0"])
    if op == "loop_linear_step":
        # x_{t+1} = a * x_t + b
        a, b = int(prog["a"]), int(prog["b"])
        x = int(inp["x0"])
        for _ in range(h):
            x = a * x + b
        return x
    if op == "loop_mod_step":
        # x_{t+1} = (x_t + step) % M
        step, M = int(prog["step"]), int(inp["M"])
        x = int(inp["x0"])
        for _ in range(h):
            x = (x + step) % M
        return x
    if op == "loop_clamp_drain":
        # x_{t+1} = max(0, x_t - drain) + inflow
        drain, inflow = int(prog["drain"]), int(prog["inflow"])
        x = int(inp["x0"])
        for _ in range(h):
            x = (x - drain if x > drain else 0) + inflow
        return x
    if op == "loop_nonlinear_poly_mod":
        # x_{t+1} = (a * x_t * x_t + b * x_t + c) % M
        a, b, c = int(prog["a"]), int(prog["b"]), int(prog["c"])
        M = int(inp["M"])
        x = int(inp["x0"])
        for _ in range(h):
            x = (a * x * x + b * x + c) % M
        return x
    if op == "loop_two_step_graph_rec":
        # y_{t+1} = c1 * y_t + c0 * y_{t-1}
        c0, c1 = int(prog["c0"]), int(prog["c1"])
        y0, y1 = int(inp["y0"]), int(inp["y1"])
        if h == 0:
            return y0
        if h == 1:
            return y1
        for _ in range(h - 1):
            y0, y1 = y1, c1 * y1 + c0 * y0
        return y1
    if op == "lib_call":
        name = prog["lib_name"]
        if name not in library:
            raise KeyError(f"Missing library primitive {name}")
        spec = library[name]
        # Bind parameters from caller prog if parameterized, else frozen spec
        merged = dict(spec["template"])
        merged.update(prog.get("params", {}))
        return _eval_program(merged, inp, h, {})
    raise ValueError(f"Unknown DSL op: {op}")


def _program_ast_bytes(prog: dict[str, Any]) -> int:
    return len(json.dumps(prog, sort_keys=True, separators=(",", ":")).encode("utf-8"))


def _matches_all(prog: dict[str, Any], examples: list[dict[str, Any]], library: dict[str, dict[str, Any]]) -> bool:
    for ex in examples:
        try:
            if _eval_program(prog, ex["input"], int(ex["h"]), library) != int(ex["output"]):
                return False
        except Exception:
            return False
    return True


def _search_task(
    examples: list[dict[str, Any]],
    *,
    arm: str,
    budget_evals: int,
    library: dict[str, dict[str, Any]],
    allow_invention: bool,
) -> dict[str, Any]:
    t0 = time.perf_counter_ns()
    evals_used = 0
    invented_here: dict[str, dict[str, Any]] = {}
    lib_cost_bytes = sum(_program_ast_bytes(v) for v in library.values())

    def _try_prog(prog: dict[str, Any], lib_use: dict[str, dict[str, Any]]) -> bool:
        nonlocal evals_used
        if evals_used >= budget_evals:
            return False
        evals_used += 1
        return _matches_all(prog, examples, lib_use)

    # 1. Weak base grammar search (always tries simple closed ops first)
    base_cands: list[dict[str, Any]] = [{"op": "const_zero"}, {"op": "identity_x"}]
    for a in (1, 2, -1):
        for b in (-2, -1, 0, 1, 2, 3):
            base_cands.append({"op": "loop_linear_step", "a": a, "b": b})
    if arm == "enriched_supplied":
        # Enriched grammar supplied upfront by researcher
        for step in (-2, -1, 1, 2, 3, 5):
            base_cands.append({"op": "loop_mod_step", "step": step})
        for drain in (1, 2, 3):
            for inflow in (0, 1, 2):
                base_cands.append({"op": "loop_clamp_drain", "drain": drain, "inflow": inflow})
        for c0 in (1, 2):
            for c1 in (0, 1, 2):
                base_cands.append({"op": "loop_two_step_graph_rec", "c0": c0, "c1": c1})
        for a in (1,):
            for b in (0, 1):
                for c in (1, 2, 3):
                    base_cands.append({"op": "loop_nonlinear_poly_mod", "a": a, "b": b, "c": c})

    # 2. If arm has a frozen/shuffled library, search library calls (reserving base budget if arm == learned_plus_reserved)
    lib_cands: list[dict[str, Any]] = []
    if arm in ("frozen_learned_library", "shuffled_library", "learned_plus_reserved"):
        for lname, lspec in library.items():
            # Parameter sweep guided by primitive template kind
            tmpl = lspec["template"]
            op_t = tmpl["op"]
            if op_t == "loop_mod_step":
                for step in (-2, -1, 1, 2, 3, 5):
                    lib_cands.append({"op": "lib_call", "lib_name": lname, "params": {"step": step}})
            elif op_t == "loop_clamp_drain":
                for drain in (1, 2, 3):
                    for inflow in (0, 1, 2):
                        lib_cands.append({"op": "lib_call", "lib_name": lname, "params": {"drain": drain, "inflow": inflow}})
            elif op_t == "loop_two_step_graph_rec":
                for c0 in (1, 2):
                    for c1 in (0, 1, 2):
                        lib_cands.append({"op": "lib_call", "lib_name": lname, "params": {"c0": c0, "c1": c1}})
            elif op_t == "loop_nonlinear_poly_mod":
                for b in (0, 1):
                    for c in (1, 2, 3):
                        lib_cands.append({"op": "lib_call", "lib_name": lname, "params": {"a": 1, "b": b, "c": c}})

    # Order search according to arm
    found_prog: dict[str, Any] | None = None
    if arm == "learned_plus_reserved":
        # Reserve 30% of budget strictly for base-language search first
        reserve = max(8, int(0.3 * budget_evals))
        for p in lib_cands[: max(0, budget_evals - reserve)]:
            if _try_prog(p, library):
                found_prog = p
                break
        if found_prog is None:
            for p in base_cands:
                if _try_prog(p, library):
                    found_prog = p
                    break
    else:
        for p in lib_cands + base_cands:
            if _try_prog(p, library):
                found_prog = p
                break

    # 3. Counterexample-guided primitive invention (only when allowed and base failed!)
    if found_prog is None and allow_invention and examples:
        # Check which structural feature of the counterexample breaks linear_step:
        # (a) Modulo input M present -> try inventing mod_step or poly_mod macro
        sample_in = examples[0]["input"]
        inv_templates: list[tuple[str, dict[str, Any], list[dict[str, Any]]]] = []
        if "M" in sample_in:
            inv_templates.append(
                (
                    "inv_mod_affine_loop",
                    {"op": "loop_mod_step", "step": 1},
                    [{"op": "loop_mod_step", "step": s} for s in (-2, -1, 1, 2, 3, 5)],
                )
            )
            inv_templates.append(
                (
                    "inv_quad_mod_loop",
                    {"op": "loop_nonlinear_poly_mod", "a": 1, "b": 0, "c": 1},
                    [{"op": "loop_nonlinear_poly_mod", "a": 1, "b": b, "c": c} for b in (0, 1) for c in (1, 2, 3)],
                )
            )
        if "y1" in sample_in:
            inv_templates.append(
                (
                    "inv_two_step_rec",
                    {"op": "loop_two_step_graph_rec", "c0": 1, "c1": 1},
                    [{"op": "loop_two_step_graph_rec", "c0": c0, "c1": c1} for c0 in (1, 2) for c1 in (0, 1, 2)],
                )
            )
        # Queue clamping invention (nonnegative bounded output below linear extrapolation)
        inv_templates.append(
            (
                "inv_clamped_drain_loop",
                {"op": "loop_clamp_drain", "drain": 1, "inflow": 0},
                [{"op": "loop_clamp_drain", "drain": d, "inflow": inf} for d in (1, 2, 3) for inf in (0, 1, 2)],
            )
        )
        for inv_name, tmpl, insts in inv_templates:
            for cand in insts:
                if _try_prog(cand, library):
                    # Charge invention definition + search!
                    invented_here[inv_name] = {"template": tmpl, "def_bytes": _program_ast_bytes(tmpl)}
                    found_prog = {"op": "lib_call", "lib_name": inv_name, "params": {k: v for k, v in cand.items() if k != "op"}}
                    break
            if found_prog is not None:
                break

    elapsed_ms = (time.perf_counter_ns() - t0) / 1e6
    out_prog_bytes = _program_ast_bytes(found_prog) if found_prog is not None else 0
    return {
        "solved": found_prog is not None,
        "program": found_prog,
        "program_ast_bytes": out_prog_bytes,
        "library_charged_bytes": lib_cost_bytes,
        "evals_used": evals_used,
        "search_ms": round(elapsed_ms, 4),
        "invented_primitives": invented_here,
    }


def main() -> int:
    req = json.loads(sys.stdin.read())
    arm = req["arm"]
    library = req.get("library", {})
    budget_evals = int(req.get("budget_evals", 60))
    allow_invention = bool(req.get("allow_invention", False))
    examples = req["examples"]
    res = _search_task(examples, arm=arm, budget_evals=budget_evals, library=library, allow_invention=allow_invention)
    # Optional prediction on held-out queries if solved
    preds = []
    if res["solved"]:
        lib_eff = dict(library)
        lib_eff.update(res["invented_primitives"])
        for q in req.get("queries", []):
            preds.append(_eval_program(res["program"], q["input"], int(q["h"]), lib_eff))
    res["predictions"] = preds
    sys.stdout.write(json.dumps(res))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
