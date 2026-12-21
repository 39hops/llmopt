#!/usr/bin/env python3
"""Standalone clean-room blind answer-dynamics proposer.

Strictly pure Python standard library. Zero imports from external packages or repositories.
Given opaque training trajectories `(x0, [q(0), ..., q(T)])` and test queries `(x0, horizon)`,
discovers a minimal reduced predictor `(encode_ast, step_g_ast, readout_d_ast)` that forecasts
`q(t)` strictly from `z = E(x0)` without consulting raw state `x0` after encoding.

Logs every rejected hypothesis, discovery cost, primitive cost, and explicit abstention reason.
Supports primitive-removal ablations:
  --disable-periods
  --disable-run-grouping
  --disable-thresholding
  --disable-rle
  --disable-differences
  --disable-cyclic-aggregators
  --disable-all
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any


def _eval_encode(ast: dict[str, Any], x0: list[int], public_meta: dict[str, Any]) -> Any:
    op = ast["op"]
    if op == "const_zero":
        return 0
    if op == "sum":
        return sum(x0)
    if op == "weighted_sum":
        wts = public_meta["symbol_weights"]
        return sum(wts[v] for v in x0)
    if op == "weighted_sum_mod":
        wts = public_meta["symbol_weights"]
        return sum(wts[v] for v in x0) % ast["mod"]
    if op == "sum_mod":
        return sum(x0) % ast["mod"]
    if op == "even_idx_sum":
        return sum(x0[i] for i in range(0, len(x0), 2))
    if op == "coord_val":
        return x0[ast["idx"]]
    if op == "run_group_count":
        # Number of distinct contiguous runs
        if not x0:
            return 0
        runs = 1
        for i in range(1, len(x0)):
            if x0[i] != x0[i - 1]:
                runs += 1
        return runs
    if op == "max_one_run_cyclic":
        n = len(x0)
        if n == 0:
            return 0
        if all(v == 1 for v in x0):
            return n
        best = cur = 0
        for v in x0 + x0:
            if v == 1:
                cur += 1
                if cur > best:
                    best = cur
            else:
                cur = 0
        return min(n, best)
    if op == "sparse_pair_sum":
        return x0[ast["i"]] + x0[ast["j"]]
    if op == "quad_inv":
        return x0[ast["j"]] - x0[ast["i"]] * x0[ast["i"]]
    if op == "threshold_count":
        thr = ast["thr"]
        return sum(1 for v in x0 if v >= thr)
    if op == "seq_buffer":
        # Stores the first p observed q values computed from training-time transitionless surrogate;
        # ONLY valid when exact initial q_seq window is encoded at t=0 via AST tuple:
        return list(ast["init_window"])
    raise ValueError(f"Unsupported encode op: {op}")


def _eval_step_g(ast: dict[str, Any], z: Any) -> Any:
    op = ast["op"]
    if op == "id":
        return z
    if op == "const_val":
        return ast["val"]
    if op == "affine_1d":
        return ast["a"] * z + ast["b"]
    if op == "affine_mod_1d":
        return (ast["a"] * z + ast["b"]) % ast["mod"]
    if op == "piecewise_floor_step":
        return max(ast["floor"], z + ast["delta"])
    if op == "guarded_erosion_step":
        n_val = int(ast["state_len"])
        return n_val if z == n_val else max(0, z - 1)
    if op == "affine_1d_param_N":
        return int(ast["a"]) * z + int(ast["b_per_N"]) * int(ast["state_len"]) + int(ast["b_const"])
    if op == "decay_to_const":
        cur, step_idx = z
        t_settle = ast["t_settle"]
        if step_idx + 1 >= t_settle:
            return [ast["val"], step_idx + 1]
        return [cur, step_idx + 1]
    if op == "cyclic_shift_buf":
        buf, ptr = z
        return [buf, (ptr + 1) % len(buf)]
    if op == "pair_step":
        return [z[1], ast["c0"] * z[0] + ast["c1"] * z[1] + ast["bias"]]
    raise ValueError(f"Unsupported step_g op: {op}")


def _eval_readout_d(ast: dict[str, Any], z: Any) -> int:
    op = ast["op"]
    if op == "id":
        return int(z)
    if op == "first":
        return int(z[0])
    if op == "buf_at_ptr":
        buf, ptr = z
        return int(buf[ptr])
    raise ValueError(f"Unsupported readout_d op: {op}")


def _check_encode_matches_q0(
    enc_ast: dict[str, Any],
    trajs: list[dict[str, Any]],
    public_meta: dict[str, Any],
) -> bool:
    for tr in trajs:
        if _eval_encode(enc_ast, tr["x0"], public_meta) != tr["q_seq"][0]:
            return False
    return True


def _primitive_cost_bits(enc_ast: dict[str, Any], step_ast: dict[str, Any], read_ast: dict[str, Any]) -> int:
    # Charge AST serialization bits honestly (JSON length * 8).
    return 8 * len(json.dumps({"E": enc_ast, "G": step_ast, "D": read_ast}, sort_keys=True))


def _fit_and_search_task(
    task: dict[str, Any],
    *,
    disable_periods: bool,
    disable_run_grouping: bool,
    disable_thresholding: bool,
    disable_rle: bool,
    disable_differences: bool,
    disable_cyclic_aggregators: bool,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    trajs = task["train_trajectories"]
    pub = task.get("public_meta", {})
    alpha = int(task["alphabet_size"])
    slen = int(task["state_len"])
    rejected: list[dict[str, Any]] = []
    tried = 0

    def _reject(name: str, reason: str) -> None:
        rejected.append({"hypothesis": name, "reason": reason})

    # Build candidate initial encoders E(x0) from allowed primitives:
    enc_candidates: list[tuple[str, dict[str, Any]]] = []
    if not disable_cyclic_aggregators:
        if "symbol_weights" in pub:
            enc_candidates.append(("weighted_sum", {"op": "weighted_sum"}))
            enc_candidates.append((f"weighted_sum_mod_{alpha}", {"op": "weighted_sum_mod", "mod": alpha}))
        enc_candidates.append(("sum", {"op": "sum"}))
        enc_candidates.append((f"sum_mod_{alpha}", {"op": "sum_mod", "mod": alpha}))
        enc_candidates.append(("even_idx_sum", {"op": "even_idx_sum"}))
    if not disable_thresholding and alpha >= 2:
        for thr_i in range(1, alpha):
            enc_candidates.append((f"threshold_ge_{thr_i}", {"op": "threshold_count", "thr": thr_i}))
    if not disable_run_grouping and not disable_rle:
        enc_candidates.append(("run_group_count", {"op": "run_group_count"}))
        if alpha == 2:
            enc_candidates.append(("max_one_run_cyclic", {"op": "max_one_run_cyclic"}))
    if slen >= 2:
        enc_candidates.append(("sparse_pair_sum_0_1", {"op": "sparse_pair_sum", "i": 0, "j": 1}))
        enc_candidates.append(("quad_inv_0_1", {"op": "quad_inv", "i": 0, "j": 1}))
    if slen > 0:
        for i in range(min(3, slen)):
            enc_candidates.append((f"coord_{i}", {"op": "coord_val", "idx": i}))

    # 1) Filter encoders matching q(0) across ALL training trajectories:
    valid_encs: list[tuple[str, dict[str, Any]]] = []
    for e_name, e_ast in enc_candidates:
        tried += 1
        if _check_encode_matches_q0(e_ast, trajs, pub):
            valid_encs.append((e_name, e_ast))
        else:
            _reject(f"enc_{e_name}", "q0_mismatch")

    # CEGAR: detect collision `q(t1)==q(t2)` with `q(t1+1)!=q(t2+1)` (1-step non-Markovianity):
    next_by_q: dict[int, set[int]] = {}
    cegar_witness: dict[str, Any] | None = None
    for tr in trajs:
        qs = tr["q_seq"]
        for t in range(len(qs) - 1):
            s_q = next_by_q.setdefault(qs[t], set())
            s_q.add(qs[t + 1])
            if len(s_q) > 1 and cegar_witness is None:
                cegar_witness = {"q": qs[t], "distinct_next_q": sorted(s_q)}
    one_step_collision = cegar_witness is not None
    if one_step_collision:
        _reject("cegar_1d_markov_q", f"collision_witness={cegar_witness}")

    # 1b) Guarded cyclic erosion `z if z == N else max(0, z - 1)` preferred over unguarded `max(0, z - 1)` (`Y0.04`):
    if not disable_rle and valid_encs:
        for e_name, e_ast in valid_encs:
            tried += 1
            ok_guard = all(
                tr["q_seq"][t + 1] == (slen if tr["q_seq"][t] == slen else max(0, tr["q_seq"][t] - 1))
                for tr in trajs
                for t in range(len(tr["q_seq"]) - 1)
            )
            if ok_guard:
                step_ast = {"op": "guarded_erosion_step", "state_len": slen}
                read_ast = {"op": "id"}
                preds = []
                for qr in task["test_queries"]:
                    z = _eval_encode(e_ast, qr["x0"], pub)
                    for _ in range(qr["horizon"]):
                        z = _eval_step_g(step_ast, z)
                    preds.append({"query_id": qr["query_id"], "q_pred": _eval_readout_d(read_ast, z), "source": "G_from_z"})
                return {
                    "task_id": task["task_id"],
                    "status": "DISCOVERED",
                    "discovered_kind": "guarded_piecewise_floor_decay",
                    "encode_ast": e_ast,
                    "step_g_ast": step_ast,
                    "readout_d_ast": read_ast,
                    "primitive_cost_bits": _primitive_cost_bits(e_ast, step_ast, read_ast),
                    "hypotheses_tried": tried,
                    "rejected_hypotheses_count": len(rejected),
                    "rejected_sample": rejected[:8],
                    "search_wall_ms": round((time.perf_counter() - t0) * 1e3, 4),
                    "predictions": preds,
                }
            _reject(f"piecewise_decay_{e_name}", "guarded_erosion_mismatch")

    # 2) Constant / absorbing-to-constant check (independent of E if eventually identical):
    t_len_min = min(len(tr["q_seq"]) for tr in trajs)
    if t_len_min >= 5:
        tail_vals = {tr["q_seq"][t] for tr in trajs for t in range(t_len_min - 3, t_len_min)}
        tried += 1
        if len(tail_vals) == 1:
            c_val = next(iter(tail_vals))
            t_settle = 0
            for tr in trajs:
                qs = tr["q_seq"]
                for t in range(len(qs) - 1, -1, -1):
                    if qs[t] != c_val:
                        t_settle = max(t_settle, t + 1)
                        break
            enc_ast = {"op": "const_zero"}
            if t_settle == 0:
                step_ast = {"op": "const_val", "val": c_val}
                read_ast = {"op": "id"}
                return {
                    "task_id": task["task_id"],
                    "status": "DISCOVERED",
                    "discovered_kind": "global_constant",
                    "encode_ast": enc_ast,
                    "step_g_ast": step_ast,
                    "readout_d_ast": read_ast,
                    "primitive_cost_bits": _primitive_cost_bits(enc_ast, step_ast, read_ast),
                    "hypotheses_tried": tried,
                    "rejected_hypotheses_count": len(rejected),
                    "rejected_sample": rejected[:8],
                    "search_wall_ms": round((time.perf_counter() - t0) * 1e3, 4),
                    "predictions": [
                        {"query_id": qr["query_id"], "q_pred": int(c_val), "source": "G_from_z"}
                        for qr in task["test_queries"]
                    ],
                }
            step_ast = {"op": "decay_to_const", "val": c_val, "t_settle": t_settle}
            read_ast = {"op": "first"}
            return {
                "task_id": task["task_id"],
                "status": "DISCOVERED",
                "discovered_kind": "transient_to_constant",
                "encode_ast": enc_ast,
                "step_g_ast": step_ast,
                "readout_d_ast": read_ast,
                "settle_step": t_settle,
                "primitive_cost_bits": _primitive_cost_bits(enc_ast, step_ast, read_ast),
                "hypotheses_tried": tried,
                "rejected_hypotheses_count": len(rejected),
                "rejected_sample": rejected[:8],
                "search_wall_ms": round((time.perf_counter() - t0) * 1e3, 4),
                "predictions": [
                    {
                        "query_id": qr["query_id"],
                        "q_pred": int(c_val) if qr["horizon"] >= t_settle else None,
                        "source": "G_from_z",
                    }
                    for qr in task["test_queries"]
                ],
            }
        _reject("absorbing_constant", f"tail_vals_size={len(tail_vals)}")

    # 3) Try identity / exact conserved scalar (only if encoder matched q0):
    for e_name, e_ast in valid_encs:
        tried += 1
        if all(len(set(tr["q_seq"])) == 1 for tr in trajs):
            step_ast = {"op": "id"}
            read_ast = {"op": "id"}
            preds = []
            for qr in task["test_queries"]:
                z = _eval_encode(e_ast, qr["x0"], pub)
                for _ in range(qr["horizon"]):
                    z = _eval_step_g(step_ast, z)
                preds.append({"query_id": qr["query_id"], "q_pred": _eval_readout_d(read_ast, z), "source": "G_from_z"})
            return {
                "task_id": task["task_id"],
                "status": "DISCOVERED",
                "discovered_kind": "conserved_scalar",
                "encode_ast": e_ast,
                "step_g_ast": step_ast,
                "readout_d_ast": read_ast,
                "primitive_cost_bits": _primitive_cost_bits(e_ast, step_ast, read_ast),
                "hypotheses_tried": tried,
                "rejected_hypotheses_count": len(rejected),
                "rejected_sample": rejected[:8],
                "search_wall_ms": round((time.perf_counter() - t0) * 1e3, 4),
                "predictions": preds,
            }
        _reject(f"conserved_{e_name}", "q_varies_in_time")

    # 4) Try finite-difference / affine 1D rules: `q(t+1) = a*q(t) + b` and `(q(t)+d) mod m`:
    if not disable_differences and valid_encs:
        e_name, e_ast = valid_encs[0]
        # 4a) Constant first difference `q(t+1) - q(t) == d`:
        diffs = {tr["q_seq"][t + 1] - tr["q_seq"][t] for tr in trajs for t in range(len(tr["q_seq"]) - 1)}
        tried += 1
        if len(diffs) == 1:
            d_val = next(iter(diffs))
            step_ast = {"op": "affine_1d", "a": 1, "b": d_val}
            read_ast = {"op": "id"}
            preds = []
            for qr in task["test_queries"]:
                z = _eval_encode(e_ast, qr["x0"], pub)
                for _ in range(qr["horizon"]):
                    z = _eval_step_g(step_ast, z)
                preds.append({"query_id": qr["query_id"], "q_pred": _eval_readout_d(read_ast, z), "source": "G_from_z"})
            return {
                "task_id": task["task_id"],
                "status": "DISCOVERED",
                "discovered_kind": "affine_shift_1d",
                "encode_ast": e_ast,
                "step_g_ast": step_ast,
                "readout_d_ast": read_ast,
                "primitive_cost_bits": _primitive_cost_bits(e_ast, step_ast, read_ast),
                "hypotheses_tried": tried,
                "rejected_hypotheses_count": len(rejected),
                "rejected_sample": rejected[:8],
                "search_wall_ms": round((time.perf_counter() - t0) * 1e3, 4),
                "predictions": preds,
            }
        _reject("const_diff_1d", f"diff_set_size={len(diffs)}")

        # 4b) Anti-symmetric / affine 1D `q(t+1) = -q(t) + b`, emitting parameterized-N AST when `b % N == 0` (`Y0.04`):
        sums_adj = {tr["q_seq"][t + 1] + tr["q_seq"][t] for tr in trajs for t in range(len(tr["q_seq"]) - 1)}
        tried += 1
        if len(sums_adj) == 1:
            b_val = next(iter(sums_adj))
            if slen > 0 and b_val % slen == 0 and b_val != 0:
                step_ast = {"op": "affine_1d_param_N", "a": -1, "b_per_N": b_val // slen, "b_const": 0, "state_len": slen}
            else:
                step_ast = {"op": "affine_1d", "a": -1, "b": b_val}
            read_ast = {"op": "id"}
            preds = []
            for qr in task["test_queries"]:
                z = _eval_encode(e_ast, qr["x0"], pub)
                for _ in range(qr["horizon"]):
                    z = _eval_step_g(step_ast, z)
                preds.append({"query_id": qr["query_id"], "q_pred": _eval_readout_d(read_ast, z), "source": "G_from_z"})
            return {
                "task_id": task["task_id"],
                "status": "DISCOVERED",
                "discovered_kind": "affine_reflect_1d",
                "encode_ast": e_ast,
                "step_g_ast": step_ast,
                "readout_d_ast": read_ast,
                "primitive_cost_bits": _primitive_cost_bits(e_ast, step_ast, read_ast),
                "hypotheses_tried": tried,
                "rejected_hypotheses_count": len(rejected),
                "rejected_sample": rejected[:8],
                "search_wall_ms": round((time.perf_counter() - t0) * 1e3, 4),
                "predictions": preds,
            }
        _reject("affine_reflect_1d", f"adj_sum_set_size={len(sums_adj)}")

        # 4c) Modular affine shift `q(t+1) = (q(t) + d) mod alpha`:
        if alpha >= 2:
            mod_diffs = {
                (tr["q_seq"][t + 1] - tr["q_seq"][t]) % alpha
                for tr in trajs
                for t in range(len(tr["q_seq"]) - 1)
            }
            tried += 1
            if len(mod_diffs) == 1:
                d_m = next(iter(mod_diffs))
                step_ast = {"op": "affine_mod_1d", "a": 1, "b": d_m, "mod": alpha}
                read_ast = {"op": "id"}
                preds = []
                for qr in task["test_queries"]:
                    z = _eval_encode(e_ast, qr["x0"], pub)
                    for _ in range(qr["horizon"]):
                        z = _eval_step_g(step_ast, z)
                    preds.append({"query_id": qr["query_id"], "q_pred": _eval_readout_d(read_ast, z), "source": "G_from_z"})
                return {
                    "task_id": task["task_id"],
                    "status": "DISCOVERED",
                    "discovered_kind": "affine_mod_shift_1d",
                    "encode_ast": e_ast,
                    "step_g_ast": step_ast,
                    "readout_d_ast": read_ast,
                    "primitive_cost_bits": _primitive_cost_bits(e_ast, step_ast, read_ast),
                    "hypotheses_tried": tried,
                    "rejected_hypotheses_count": len(rejected),
                    "rejected_sample": rejected[:8],
                    "search_wall_ms": round((time.perf_counter() - t0) * 1e3, 4),
                    "predictions": preds,
                }
            _reject(f"affine_mod_{alpha}", f"mod_diff_set_size={len(mod_diffs)}")

    # 5) Pure periodic buffer search `p in {2, 3, 4}` (ONLY if periods enabled!):
    if not disable_periods:
        for p in (2, 3, 4):
            tried += 1
            ok_p = True
            for tr in trajs:
                qs = tr["q_seq"]
                for t in range(len(qs) - p):
                    if qs[t + p] != qs[t]:
                        ok_p = False
                        break
                if not ok_p:
                    break
            if ok_p:
                # NOTE: predicting test query `x0` for a period-p rule needs initial window `[q(0),...,q(p-1)]`
                # supplied externally by a p-step encoder — flag honestly as `PERIOD_REQUIRES_P_WINDOW_ENCODER`!
                enc_ast = {"op": "period_window_encoder", "p": p}
                step_ast = {"op": "cyclic_shift_buf", "p": p}
                read_ast = {"op": "buf_at_ptr"}
                return {
                    "task_id": task["task_id"],
                    "status": "DISCOVERED_PERIODIC_REQUIRES_WINDOW_ENCODING",
                    "discovered_kind": f"periodic_p{p}",
                    "period_p": p,
                    "one_step_collision_observed": one_step_collision,
                    "encode_ast": enc_ast,
                    "step_g_ast": step_ast,
                    "readout_d_ast": read_ast,
                    "primitive_cost_bits": _primitive_cost_bits(enc_ast, step_ast, read_ast),
                    "hypotheses_tried": tried,
                    "rejected_hypotheses_count": len(rejected),
                    "rejected_sample": rejected[:8],
                    "search_wall_ms": round((time.perf_counter() - t0) * 1e3, 4),
                    "predictions": [
                        {"query_id": qr["query_id"], "q_pred": None, "source": f"NEEDS_INITIAL_{p}_STEP_WINDOW_E"}
                        for qr in task["test_queries"]
                    ],
                }
            _reject(f"period_{p}", "trajectory_period_mismatch")

    return {
        "task_id": task["task_id"],
        "status": "ABSTAINED",
        "discovered_kind": "abstained",
        "abstain_reason": (
            "NON_MARKOVIAN_1STEP_COLLISION_AND_NO_SIMPLE_LAW"
            if one_step_collision
            else "NO_PRIMITIVE_LAW_MATCHED_TRAINING_TRAJECTORIES"
        ),
        "one_step_collision_observed": one_step_collision,
        "valid_encoders_found": [e[0] for e in valid_encs],
        "primitive_cost_bits": 0,
        "hypotheses_tried": tried,
        "rejected_hypotheses_count": len(rejected),
        "rejected_sample": rejected[:12],
        "search_wall_ms": round((time.perf_counter() - t0) * 1e3, 4),
        "predictions": [
            {"query_id": qr["query_id"], "q_pred": None, "source": "ABSTAINED"}
            for qr in task["test_queries"]
        ],
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--disable-periods", action="store_true")
    ap.add_argument("--disable-run-grouping", action="store_true")
    ap.add_argument("--disable-thresholding", action="store_true")
    ap.add_argument("--disable-rle", action="store_true")
    ap.add_argument("--disable-differences", action="store_true")
    ap.add_argument("--disable-cyclic-aggregators", action="store_true")
    ap.add_argument("--disable-all", action="store_true")
    args = ap.parse_args(argv)

    da = bool(args.disable_all)
    payload = json.loads(Path(args.input).read_text(encoding="utf-8"))
    results = [
        _fit_and_search_task(
            task,
            disable_periods=da or bool(args.disable_periods),
            disable_run_grouping=da or bool(args.disable_run_grouping),
            disable_thresholding=da or bool(args.disable_thresholding),
            disable_rle=da or bool(args.disable_rle),
            disable_differences=da or bool(args.disable_differences),
            disable_cyclic_aggregators=da or bool(args.disable_cyclic_aggregators),
        )
        for task in payload["tasks"]
    ]
    out = {
        "benchmark_id": payload["benchmark_id"],
        "proposer_flags": {
            "disable_periods": da or bool(args.disable_periods),
            "disable_run_grouping": da or bool(args.disable_run_grouping),
            "disable_thresholding": da or bool(args.disable_thresholding),
            "disable_rle": da or bool(args.disable_rle),
            "disable_differences": da or bool(args.disable_differences),
            "disable_cyclic_aggregators": da or bool(args.disable_cyclic_aggregators),
        },
        "n_tasks": len(results),
        "results": results,
    }
    Path(args.output).write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
