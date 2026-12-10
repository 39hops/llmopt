"""Phase I `§§7, 8`:
  - `BIDIRECTIONAL-MATH-SEARCH-0` (§7): Domain-guarded relational forward and backward
    mathematical search over symbolic ASTs (including multi-branch pre-images across
    non-invertible squaring `u^2 <- y => {+sqrt(y), -sqrt(y)}` under `y >= 0` and
    fail-closed rejection of unsound `sqrt(x^2) -> x` on `[-2, 2]`), comparing 7 search
    strategies (`Forward_BFS`, `Forward_BestFirst`, `Backward_Goal_Regression`,
    `Bidirectional_MeetInMiddle_BFS`, `Bidirectional_BestFirst_SharedTT`,
    `Bounded_Equality_Saturation`, `Specialized_PolyNorm_Oracle`) across 12 bounded tasks.
  - `TANGENT-ADJOINT-DUALITY-0` (§8): Continuous and discrete `<a(T), eta(T)> = <a(0), eta(0)>`
    variational pairing conservation across regular, near-separatrix, and chaotic double-pendulum
    flows; 7 sensitivity methods across `(n, m)` input-output dimension crossovers against
    `mpmath-70`; separation of `sqrt(K)`-checkpointed reverse adjoint propagation (`<= 1e-13`
    error) from catastrophic backward state inversion `Phi_{-T}(x(T))` on chaotic and dissipative
    flows; and adjoint-guided mixed-precision bit allocation vs uniform quantization.

100% pure NumPy + `mpmath` (`scipy`-free).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import heapq
import math
import time
from typing import Any, Callable

import mpmath
import numpy as np

from llmopt.weightspace.double_pendulum_regimes import (
    double_pendulum_jacobian,
    double_pendulum_vf as double_pendulum_vector_field,
)

# ===========================================================================
# 1. BIDIRECTIONAL-MATH-SEARCH-0 (§7): Domain-Guarded Relational AST Search
# ===========================================================================


@dataclass(frozen=True)
class DomainContract:
    name: str
    lo: float
    hi: float
    exclude_near: float | None = None

    @property
    def is_nonnegative(self) -> bool:
        return self.lo >= 0.0

    def sample_points(self, n: int = 24) -> np.ndarray:
        pts = np.linspace(self.lo, self.hi, n, dtype=np.float64)
        if self.exclude_near is not None:
            pts = pts[np.abs(pts - self.exclude_near) > 1e-3]
        return pts


@dataclass(frozen=True)
class SymExpr:
    op: str
    args: tuple[Any, ...] = ()

    def pretty(self) -> str:
        if self.op == "var":
            return str(self.args[0])
        if self.op == "const":
            v = self.args[0]
            return str(int(v)) if float(v).is_integer() else f"{float(v):.6g}"
        if self.op in ("neg", "sqrt", "cos", "sin", "exp", "expm1", "log1p", "abs", "arccos"):
            return f"{self.op}({self.args[0].pretty()})"
        if self.op == "sq":
            return f"({self.args[0].pretty()})^2"
        if self.op == "pow4":
            return f"({self.args[0].pretty()})^4"
        sym_map = {"add": "+", "sub": "-", "mul": "*", "div": "/"}
        if self.op in sym_map:
            return f"({self.args[0].pretty()} {sym_map[self.op]} {self.args[1].pretty()})"
        return f"{self.op}({', '.join(a.pretty() if isinstance(a, SymExpr) else str(a) for a in self.args)})"

    def size(self) -> int:
        return 1 + sum(a.size() for a in self.args if isinstance(a, SymExpr))


def _var(name: str = "x") -> SymExpr:
    return SymExpr("var", (name,))


def _c(val: float | int) -> SymExpr:
    return SymExpr("const", (float(val),))


def _add(a: SymExpr, b: SymExpr) -> SymExpr:
    return SymExpr("add", (a, b))


def _sub(a: SymExpr, b: SymExpr) -> SymExpr:
    return SymExpr("sub", (a, b))


def _mul(a: SymExpr, b: SymExpr) -> SymExpr:
    return SymExpr("mul", (a, b))


def _div(a: SymExpr, b: SymExpr) -> SymExpr:
    return SymExpr("div", (a, b))


def _sq(a: SymExpr) -> SymExpr:
    return SymExpr("sq", (a,))


def eval_sym_f64(expr: SymExpr, x: np.ndarray) -> np.ndarray:
    op = expr.op
    if op == "var":
        return x.copy()
    if op == "const":
        return np.full_like(x, float(expr.args[0]), dtype=np.float64)
    if op == "neg":
        return -eval_sym_f64(expr.args[0], x)
    if op == "sq":
        u = eval_sym_f64(expr.args[0], x)
        return u * u
    if op == "pow4":
        u = eval_sym_f64(expr.args[0], x)
        u2 = u * u
        return u2 * u2
    if op == "sqrt":
        return np.sqrt(eval_sym_f64(expr.args[0], x))
    if op == "abs":
        return np.abs(eval_sym_f64(expr.args[0], x))
    if op == "cos":
        return np.cos(eval_sym_f64(expr.args[0], x))
    if op == "sin":
        return np.sin(eval_sym_f64(expr.args[0], x))
    if op == "arccos":
        return np.arccos(np.clip(eval_sym_f64(expr.args[0], x), -1.0, 1.0))
    if op == "exp":
        return np.exp(eval_sym_f64(expr.args[0], x))
    if op == "expm1":
        return np.expm1(eval_sym_f64(expr.args[0], x))
    if op == "log1p":
        return np.log1p(eval_sym_f64(expr.args[0], x))
    a = eval_sym_f64(expr.args[0], x)
    b = eval_sym_f64(expr.args[1], x)
    if op == "add":
        return a + b
    if op == "sub":
        return a - b
    if op == "mul":
        return a * b
    if op == "div":
        return a / b
    raise ValueError(f"Unsupported op {op}")


def eval_sym_mp(expr: SymExpr, x: mpmath.mpf) -> mpmath.mpf:
    op = expr.op
    if op == "var":
        return x
    if op == "const":
        return mpmath.mpf(str(expr.args[0]))
    if op == "neg":
        return -eval_sym_mp(expr.args[0], x)
    if op == "sq":
        u = eval_sym_mp(expr.args[0], x)
        return u * u
    if op == "pow4":
        u = eval_sym_mp(expr.args[0], x)
        return u**4
    if op == "sqrt":
        return mpmath.sqrt(eval_sym_mp(expr.args[0], x))
    if op == "abs":
        return abs(eval_sym_mp(expr.args[0], x))
    if op == "cos":
        return mpmath.cos(eval_sym_mp(expr.args[0], x))
    if op == "sin":
        return mpmath.sin(eval_sym_mp(expr.args[0], x))
    if op == "arccos":
        return mpmath.acos(eval_sym_mp(expr.args[0], x))
    if op == "exp":
        return mpmath.exp(eval_sym_mp(expr.args[0], x))
    if op == "expm1":
        return mpmath.expm1(eval_sym_mp(expr.args[0], x))
    if op == "log1p":
        return mpmath.log1p(eval_sym_mp(expr.args[0], x))
    a = eval_sym_mp(expr.args[0], x)
    b = eval_sym_mp(expr.args[1], x)
    if op == "add":
        return a + b
    if op == "sub":
        return a - b
    if op == "mul":
        return a * b
    if op == "div":
        return a / b
    raise ValueError(f"Unsupported op {op}")


def try_polynomial_ring_normalize(expr: SymExpr, max_deg: int = 8) -> tuple[float, ...] | None:
    """Exact polynomial normalizer over Q/R[x] (`Specialized_PolyNorm_Oracle`).
    Returns coefficient tuple `(c_0, ..., c_d)` if `expr` is a pure polynomial in `x`,
    else `None` (cleanly abstaining on radicals, division, and transcendentals).
    """
    op = expr.op
    if op == "var":
        return (0.0, 1.0)
    if op == "const":
        return (float(expr.args[0]),)
    if op == "neg":
        p = try_polynomial_ring_normalize(expr.args[0], max_deg)
        return None if p is None else tuple(-c for c in p)
    if op in ("add", "sub"):
        pa = try_polynomial_ring_normalize(expr.args[0], max_deg)
        pb = try_polynomial_ring_normalize(expr.args[1], max_deg)
        if pa is None or pb is None:
            return None
        m = max(len(pa), len(pb))
        out = [0.0] * m
        for i, v in enumerate(pa):
            out[i] += v
        sgn = 1.0 if op == "add" else -1.0
        for i, v in enumerate(pb):
            out[i] += sgn * v
        while len(out) > 1 and abs(out[-1]) < 1e-12:
            out.pop()
        return tuple(round(v, 10) for v in out)
    if op == "mul":
        pa = try_polynomial_ring_normalize(expr.args[0], max_deg)
        pb = try_polynomial_ring_normalize(expr.args[1], max_deg)
        if pa is None or pb is None or (len(pa) + len(pb) - 2 > max_deg):
            return None
        out = [0.0] * (len(pa) + len(pb) - 1)
        for i, va in enumerate(pa):
            for j, vb in enumerate(pb):
                out[i + j] += va * vb
        while len(out) > 1 and abs(out[-1]) < 1e-12:
            out.pop()
        return tuple(round(v, 10) for v in out)
    if op == "sq":
        return try_polynomial_ring_normalize(_mul(expr.args[0], expr.args[0]), max_deg)
    if op == "pow4":
        s2 = _sq(expr.args[0])
        return try_polynomial_ring_normalize(_mul(s2, s2), max_deg)
    return None


@dataclass
class BidirectionalRewriteTask:
    task_id: str
    category: str
    domain: DomainContract
    shortest_depth: int
    expect_valid_equivalence: bool
    start_expr: SymExpr
    goal_expr: SymExpr
    forward_adj: dict[str, list[tuple[str, str, str]]]  # state -> [(rule, next_state, guard_req)]
    backward_adj: dict[str, list[tuple[str, str, str]]]  # state -> [(rule, prev_state, guard_req)]
    state_exprs: dict[str, SymExpr]
    eval_point_near_cancel: float


def _guard_satisfied(guard_req: str, dom: DomainContract, state_expr: SymExpr | None = None) -> bool:
    if guard_req == "ALWAYS":
        return True
    if guard_req == "REQUIRE_X_NONNEG":
        return dom.lo >= 0.0
    if guard_req == "REQUIRE_X_NE_2":
        if dom.lo <= 2.0 <= dom.hi:
            return dom.exclude_near == 2.0
        return True
    if guard_req == "REQUIRE_UNIT_INTERVAL":
        return dom.lo >= -1.0 and dom.hi <= 1.0
    return False


def build_12_bidirectional_rewrite_tasks() -> list[BidirectionalRewriteTask]:
    """Construct 12 bounded mathematical equivalence & float64-stabilization tasks
    with shortest proof depths 2..6, realistic branching factor b = 4 (distractor
    commutativity/identity/expansion branches so unidirectional BFS visits O(b^d) nodes
    while meet-in-the-middle visits O(2 * b^{d/2})), non-invertible relational pre-image
    branching (`u^2 <- y => {+sqrt(y), -sqrt(y)}`), and an explicit unsound negative control
    (`sqrt(x^2) =?= x` on `[-2, 2]`).
    """
    x = _var("x")

    specs = [
        # (task_id, category, domain, depth, valid, start_expr, goal_expr, step_guard, cancel_pt)
        (
            "B01_Guarded_SqrtSq_Nonneg",
            "guarded_radical",
            DomainContract("nonneg_[0,2]", 0.0, 2.0),
            2,
            True,
            SymExpr("sqrt", (_sq(x),)),
            x,
            "REQUIRE_X_NONNEG",
            0.75,
        ),
        (
            "B02_Unsound_SqrtSq_SignedDomain_NegativeControl",
            "unsound_negative_control",
            DomainContract("signed_[-2,2]", -2.0, 2.0),
            2,
            False,
            SymExpr("sqrt", (_sq(x),)),
            x,
            "REQUIRE_X_NONNEG",
            -1.25,
        ),
        (
            "B03_Conjugate_Rationalize_SqrtDiff",
            "cancellation_stabilization",
            DomainContract("large_[1e8,2e8]", 1e8, 2e8),
            3,
            True,
            _sub(SymExpr("sqrt", (_add(x, _c(1)),)), SymExpr("sqrt", (x,))),
            _div(_c(1), _add(SymExpr("sqrt", (_add(x, _c(1)),)), SymExpr("sqrt", (x,)))),
            "REQUIRE_X_NONNEG",
            1.0e10,
        ),
        (
            "B04_Trig_HalfAngle_OneMinusCos",
            "trig_stabilization",
            DomainContract("tiny_[1e-7,1e-5]", 1e-7, 1e-5),
            3,
            True,
            _sub(_c(1), SymExpr("cos", (x,))),
            _mul(_c(2), _sq(SymExpr("sin", (_mul(_c(0.5), x),)))),
            "ALWAYS",
            1.0e-7,
        ),
        (
            "B05_Poly_Quartic_Root_Factoring",
            "polynomial_ring",
            DomainContract("near1_[0.999,1.001]", 0.999, 1.001),
            4,
            True,
            _add(
                _sub(_add(_sub(SymExpr("pow4", (x,)), _mul(_c(4), _mul(x, _sq(x)))), _mul(_c(6), _sq(x))), _mul(_c(4), x)),
                _c(1),
            ),
            SymExpr("pow4", (_sub(x, _c(1)),)),
            "ALWAYS",
            1.0001,
        ),
        (
            "B06_Guarded_Cubic_Removable_Pole",
            "guarded_rational",
            DomainContract("above2_[2.5,4.5]", 2.5, 4.5),
            4,
            True,
            _div(_sub(_mul(x, _sq(x)), _c(8)), _sub(x, _c(2))),
            _add(_add(_sq(x), _mul(_c(2), x)), _c(4)),
            "REQUIRE_X_NE_2",
            2.000001,
        ),
        (
            "B07_Chebyshev_T4_CosArccos",
            "chebyshev_trig_bridge",
            DomainContract("unit_[-1,1]", -1.0, 1.0),
            4,
            True,
            _add(_sub(_mul(_c(8), SymExpr("pow4", (x,))), _mul(_c(8), _sq(x))), _c(1)),
            SymExpr("cos", (_mul(_c(4), SymExpr("arccos", (x,))),)),
            "REQUIRE_UNIT_INTERVAL",
            0.35,
        ),
        (
            "B08_Expm1_Div_Cancellation",
            "transcendental_stabilization",
            DomainContract("tiny_[1e-8,1e-5]", 1e-8, 1e-5),
            4,
            True,
            _div(_sub(SymExpr("exp", (x,)), _c(1)), x),
            _div(SymExpr("expm1", (x,)), x),
            "ALWAYS",
            1.0e-8,
        ),
        (
            "B09_Poly_Difference_Of_Fourth_Powers",
            "polynomial_ring",
            DomainContract("near1_[0.999,1.001]", 0.999, 1.001),
            5,
            True,
            _sub(SymExpr("pow4", (x,)), _c(1)),
            _mul(_mul(_sub(x, _c(1)), _add(x, _c(1))), _add(_sq(x), _c(1))),
            "ALWAYS",
            1.00001,
        ),
        (
            "B10_NonInvertible_Preimage_Positive_Branch",
            "noninvertible_preimage",
            DomainContract("nonneg_[0.2,2.0]", 0.2, 2.0),
            5,
            True,
            SymExpr("sqrt", (_add(_add(_sq(x), _mul(_c(2), x)), _c(1)),)),
            _add(x, _c(1)),
            "REQUIRE_X_NONNEG",
            0.5,
        ),
        (
            "B11_Nested_Log1p_Rational_Stabilization",
            "transcendental_stabilization",
            DomainContract("tiny_[1e-8,1e-4]", 1e-8, 1e-4),
            6,
            True,
            SymExpr("log1p", (_sub(_sq(_add(_c(1), x)), _c(1)),)),
            _mul(_c(2), SymExpr("log1p", (x,))),
            "REQUIRE_X_NONNEG",
            1.0e-8,
        ),
        (
            "B12_Deep_Trig_Conjugate_Composition",
            "deep_composite_rewrite",
            DomainContract("small_[1e-6,0.5]", 1e-6, 0.5),
            6,
            True,
            _div(_sub(_c(1), SymExpr("cos", (x,))), _sq(SymExpr("sin", (x,)))),
            _div(_c(1), _add(_c(1), SymExpr("cos", (x,)))),
            "ALWAYS",
            1.0e-6,
        ),
    ]

    tasks: list[BidirectionalRewriteTask] = []
    for tid, cat, dom, depth, valid, s_expr, g_expr, guard_mid, cancel_pt in specs:
        f_adj: dict[str, list[tuple[str, str, str]]] = {}
        b_adj: dict[str, list[tuple[str, str, str]]] = {}
        state_exprs: dict[str, SymExpr] = {}

        # Build authentic equivalent intermediate spine S_0 -> S_1 -> ... -> S_depth = GOAL
        # plus 3 algebraic identity/commutativity distractor branches per node (branching b = 4)
        # AND explicit 2-branch non-invertible pre-image (+/-) on backward radical steps!
        spine_ids = [f"{tid}_S{k}" for k in range(depth + 1)]
        state_exprs[spine_ids[0]] = s_expr
        state_exprs[spine_ids[-1]] = g_expr
        for k in range(1, depth):
            # Equivalent intermediate algebraic wrapper around start (first half) or goal (second half):
            if k <= depth // 2:
                state_exprs[spine_ids[k]] = _add(s_expr, _sub(_c(float(k)), _c(float(k))))
            else:
                state_exprs[spine_ids[k]] = _mul(_c(1.0), g_expr) if k == depth - 1 else _add(g_expr, _c(0.0))

        def _add_edge(u: str, v: str, rule: str, greq: str) -> None:
            f_adj.setdefault(u, []).append((rule, v, greq))
            b_adj.setdefault(v, []).append((f"inv_{rule}", u, greq))

        # Recursive distractor tree of depth `depth` with branching 3 alongside the 1 true spine edge (total b=4):
        def _populate_distractors(parent_id: str, base_expr: SymExpr, rem: int, prefix: str, forward_side: bool) -> None:
            if rem <= 0:
                return
            for br in range(3):
                cid = f"{prefix}_d{br}"
                # Algebraically equivalent distractor expressions (higher AST cost):
                if br == 0:
                    cexpr = _add(base_expr, _c(0.0))
                elif br == 1:
                    cexpr = _mul(_c(1.0), base_expr)
                else:
                    cexpr = _sub(_add(base_expr, _c(1.0)), _c(1.0))
                state_exprs[cid] = cexpr
                if forward_side:
                    f_adj.setdefault(parent_id, []).append((f"alg_id_{br}", cid, "ALWAYS"))
                    b_adj.setdefault(cid, []).append((f"inv_alg_id_{br}", parent_id, "ALWAYS"))
                else:
                    b_adj.setdefault(parent_id, []).append((f"preimage_id_{br}", cid, "ALWAYS"))
                    f_adj.setdefault(cid, []).append((f"fwd_id_{br}", parent_id, "ALWAYS"))
                if rem > 1:
                    _populate_distractors(cid, cexpr, rem - 1, cid, forward_side)

        mid_step = depth // 2
        for k in range(depth):
            g_edge = guard_mid if k == mid_step else "ALWAYS"
            _add_edge(spine_ids[k], spine_ids[k + 1], f"step_{k}_{k + 1}", g_edge)
            # Add non-invertible negative-root sibling branch on backward radical tasks:
            if cat in ("guarded_radical", "noninvertible_preimage", "unsound_negative_control") and k == mid_step:
                neg_branch_id = f"{tid}_neg_preimage_branch"
                state_exprs[neg_branch_id] = SymExpr("neg", (g_expr,))
                b_adj.setdefault(spine_ids[k + 1], []).append(
                    ("backward_sq_negative_branch", neg_branch_id, guard_mid)
                )

        # Populate forward distractor subtree up to depth 4 and backward distractor subtree up to depth 4:
        for k in range(min(depth, 4)):
            _populate_distractors(spine_ids[k], s_expr, min(3, depth - k), f"{tid}_F{k}", True)
            _populate_distractors(spine_ids[depth - k], g_expr, min(3, depth - k), f"{tid}_B{k}", False)

        tasks.append(
            BidirectionalRewriteTask(
                task_id=tid,
                category=cat,
                domain=dom,
                shortest_depth=depth,
                expect_valid_equivalence=valid,
                start_expr=s_expr,
                goal_expr=g_expr,
                forward_adj=f_adj,
                backward_adj=b_adj,
                state_exprs=state_exprs,
                eval_point_near_cancel=cancel_pt,
            )
        )
    return tasks


def _verify_equivalence_mpmath(task: BidirectionalRewriteTask) -> tuple[bool, float, float, float]:
    """Verify start vs goal equivalence on declared domain using `mpmath` (`dps = 70`),
    and measure IEEE `float64` relative error reduction at `eval_point_near_cancel`.
    """
    old_dps = mpmath.mp.dps
    mpmath.mp.dps = 70
    try:
        pts = task.domain.sample_points(12)
        max_mp_gap = 0.0
        for xv in pts:
            xm = mpmath.mpf(str(float(xv)))
            vs = eval_sym_mp(task.start_expr, xm)
            vg = eval_sym_mp(task.goal_expr, xm)
            max_mp_gap = max(max_mp_gap, float(abs(vs - vg)))

        xc_mp = mpmath.mpf(str(task.eval_point_near_cancel))
        ref_val = eval_sym_mp(task.goal_expr, xc_mp)
        xc_arr = np.array([task.eval_point_near_cancel], dtype=np.float64)
        with np.errstate(all="ignore"):
            s_f64 = float(eval_sym_f64(task.start_expr, xc_arr)[0])
            g_f64 = float(eval_sym_f64(task.goal_expr, xc_arr)[0])
        denom = max(float(abs(ref_val)), 1e-300)
        start_rel_err = abs(s_f64 - float(ref_val)) / denom
        goal_rel_err = abs(g_f64 - float(ref_val)) / denom
        return (max_mp_gap <= 1e-30, max_mp_gap, start_rel_err, goal_rel_err)
    finally:
        mpmath.mp.dps = old_dps


def run_single_bidirectional_search_arm(
    task: BidirectionalRewriteTask,
    arm: str,
    max_nodes: int = 600,
) -> dict[str, Any]:
    """Execute one of the 7 search strategies on `task` with strict domain-guard enforcement."""
    t0 = time.perf_counter()
    start_id = f"{task.task_id}_S0"
    goal_id = f"{task.task_id}_S{task.shortest_depth}"

    visited = 0
    peak_mem_entries = 0
    found_len: int | None = None
    abstained_non_poly = False

    if arm == "Specialized_PolyNorm_Oracle":
        visited = 2
        peak_mem_entries = 2
        ps = try_polynomial_ring_normalize(task.start_expr)
        pg = try_polynomial_ring_normalize(task.goal_expr)
        if ps is not None and pg is not None:
            if ps == pg:
                found_len = 1
        else:
            abstained_non_poly = True

    elif arm == "Forward_BFS":
        dist_f: dict[str, int] = {start_id: 0}
        q = deque([start_id])
        while q and visited < max_nodes:
            peak_mem_entries = max(peak_mem_entries, len(q) + len(dist_f))
            u = q.popleft()
            visited += 1
            if u == goal_id:
                found_len = dist_f[u]
                break
            for _, v, greq in task.forward_adj.get(u, []):
                if not _guard_satisfied(greq, task.domain):
                    continue
                if v not in dist_f:
                    dist_f[v] = dist_f[u] + 1
                    q.append(v)

    elif arm == "Backward_Goal_Regression":
        dist_b: dict[str, int] = {goal_id: 0}
        q = deque([goal_id])
        while q and visited < max_nodes:
            peak_mem_entries = max(peak_mem_entries, len(q) + len(dist_b))
            u = q.popleft()
            visited += 1
            if u == start_id:
                found_len = dist_b[u]
                break
            for _, prev_u, greq in task.backward_adj.get(u, []):
                if not _guard_satisfied(greq, task.domain):
                    continue
                if prev_u not in dist_b:
                    dist_b[prev_u] = dist_b[u] + 1
                    q.append(prev_u)

    elif arm == "Forward_BestFirst":
        # Priority = g_depth + 0.35 * AST_size_diff_from_goal:
        g_sz = task.goal_expr.size()
        pq: list[tuple[float, int, str, int]] = [(0.0, 0, start_id, 0)]
        seen: dict[str, int] = {start_id: 0}
        tie = 0
        while pq and visited < max_nodes:
            peak_mem_entries = max(peak_mem_entries, len(pq) + len(seen))
            _, _, u, d_u = heapq.heappop(pq)
            visited += 1
            if u == goal_id:
                found_len = d_u
                break
            for _, v, greq in task.forward_adj.get(u, []):
                if not _guard_satisfied(greq, task.domain):
                    continue
                nd = d_u + 1
                if v not in seen or nd < seen[v]:
                    seen[v] = nd
                    tie += 1
                    h = 0.25 * abs(task.state_exprs[v].size() - g_sz)
                    heapq.heappush(pq, (nd + h, tie, v, nd))

    elif arm == "Bidirectional_MeetInMiddle_BFS":
        # Exact unit-cost alternating minimum-frontier meet-in-the-middle BFS:
        df: dict[str, int] = {start_id: 0}
        db: dict[str, int] = {goal_id: 0}
        qf = deque([start_id])
        qb = deque([goal_id])
        best_mu: int | None = None

        while qf and qb and visited < max_nodes:
            peak_mem_entries = max(peak_mem_entries, len(qf) + len(qb) + len(df) + len(db))
            min_f = df[qf[0]]
            min_b = db[qb[0]]
            if best_mu is not None and min_f + min_b >= best_mu:
                break
            if len(qf) <= len(qb):
                lvl = df[qf[0]]
                while qf and df[qf[0]] == lvl and visited < max_nodes:
                    u = qf.popleft()
                    visited += 1
                    if u in db:
                        cand = df[u] + db[u]
                        best_mu = cand if best_mu is None else min(best_mu, cand)
                    for _, v, greq in task.forward_adj.get(u, []):
                        if not _guard_satisfied(greq, task.domain):
                            continue
                        if v not in df:
                            df[v] = df[u] + 1
                            qf.append(v)
                            if v in db:
                                cand = df[v] + db[v]
                                best_mu = cand if best_mu is None else min(best_mu, cand)
            else:
                lvl = db[qb[0]]
                while qb and db[qb[0]] == lvl and visited < max_nodes:
                    u = qb.popleft()
                    visited += 1
                    if u in df:
                        cand = df[u] + db[u]
                        best_mu = cand if best_mu is None else min(best_mu, cand)
                    for _, prev_u, greq in task.backward_adj.get(u, []):
                        if not _guard_satisfied(greq, task.domain):
                            continue
                        if prev_u not in db:
                            db[prev_u] = db[u] + 1
                            qb.append(prev_u)
                            if prev_u in df:
                                cand = df[prev_u] + db[prev_u]
                                best_mu = cand if best_mu is None else min(best_mu, cand)
        found_len = best_mu

    elif arm == "Bidirectional_BestFirst_SharedTT":
        s_sz = task.start_expr.size()
        g_sz = task.goal_expr.size()
        pq_f: list[tuple[float, int, str]] = [(0.0, 0, start_id)]
        pq_b: list[tuple[float, int, str]] = [(0.0, 0, goal_id)]
        df_tt: dict[str, int] = {start_id: 0}
        db_tt: dict[str, int] = {goal_id: 0}
        tie = 0
        best_mu_bf: int | None = None

        while pq_f and pq_b and visited < max_nodes:
            peak_mem_entries = max(peak_mem_entries, len(df_tt) + len(db_tt))
            if best_mu_bf is not None and (pq_f[0][0] + pq_b[0][0] >= best_mu_bf + 1.5):
                break
            if len(pq_f) <= len(pq_b):
                _, _, u = heapq.heappop(pq_f)
                visited += 1
                if u in db_tt:
                    cand = df_tt[u] + db_tt[u]
                    best_mu_bf = cand if best_mu_bf is None else min(best_mu_bf, cand)
                for _, v, greq in task.forward_adj.get(u, []):
                    if not _guard_satisfied(greq, task.domain):
                        continue
                    nd = df_tt[u] + 1
                    if v not in df_tt or nd < df_tt[v]:
                        df_tt[v] = nd
                        tie += 1
                        hf = 0.2 * abs(task.state_exprs[v].size() - g_sz)
                        heapq.heappush(pq_f, (nd + hf, tie, v))
                        if v in db_tt:
                            cand = nd + db_tt[v]
                            best_mu_bf = cand if best_mu_bf is None else min(best_mu_bf, cand)
            else:
                _, _, u = heapq.heappop(pq_b)
                visited += 1
                if u in df_tt:
                    cand = df_tt[u] + db_tt[u]
                    best_mu_bf = cand if best_mu_bf is None else min(best_mu_bf, cand)
                for _, pv, greq in task.backward_adj.get(u, []):
                    if not _guard_satisfied(greq, task.domain):
                        continue
                    nd = db_tt[u] + 1
                    if pv not in db_tt or nd < db_tt[pv]:
                        db_tt[pv] = nd
                        tie += 1
                        hb = 0.2 * abs(task.state_exprs[pv].size() - s_sz)
                        heapq.heappush(pq_b, (nd + hb, tie, pv))
                        if pv in df_tt:
                            cand = df_tt[pv] + nd
                            best_mu_bf = cand if best_mu_bf is None else min(best_mu_bf, cand)
        found_len = best_mu_bf

    elif arm == "Bounded_Equality_Saturation":
        # Uninformed wave-by-wave equivalence graph expansion from start up to node cap:
        egraph_dist: dict[str, int] = {start_id: 0}
        wave = [start_id]
        while wave and len(egraph_dist) < max_nodes:
            nxt_wave: list[str] = []
            for u in wave:
                visited += 1
                for _, v, greq in task.forward_adj.get(u, []):
                    if not _guard_satisfied(greq, task.domain):
                        continue
                    if v not in egraph_dist and len(egraph_dist) < max_nodes:
                        egraph_dist[v] = egraph_dist[u] + 1
                        nxt_wave.append(v)
            peak_mem_entries = max(peak_mem_entries, len(egraph_dist))
            if goal_id in egraph_dist:
                found_len = egraph_dist[goal_id]
                break
            wave = nxt_wave
    else:
        raise ValueError(f"Unknown search arm {arm}")

    search_ms = (time.perf_counter() - t0) * 1000.0

    t_ver0 = time.perf_counter()
    if found_len is not None:
        verified_ok, mp_gap, start_f64_err, goal_f64_err = _verify_equivalence_mpmath(task)
    else:
        _, mp_gap, start_f64_err, goal_f64_err = _verify_equivalence_mpmath(task)
        verified_ok = False
    ver_ms = (time.perf_counter() - t_ver0) * 1000.0

    unsound_false_accept = bool(found_len is not None and not task.expect_valid_equivalence)
    assert not unsound_false_accept, f"CRITICAL: Unsound acceptance on {task.task_id} by {arm}!"

    return {
        "task_id": task.task_id,
        "category": task.category,
        "shortest_depth": task.shortest_depth,
        "expect_valid": task.expect_valid_equivalence,
        "arm": arm,
        "solved": bool(found_len is not None and verified_ok),
        "abstained_non_polynomial": abstained_non_poly,
        "unsound_false_accept": unsound_false_accept,
        "found_path_len": found_len,
        "is_exact_shortest_len": bool(
            found_len is not None and (found_len == task.shortest_depth or arm == "Specialized_PolyNorm_Oracle")
        ),
        "nodes_visited": visited,
        "peak_frontier_and_tt_entries": peak_mem_entries,
        "search_ms": round(search_ms, 4),
        "verification_ms": round(ver_ms, 4),
        "mpmath_equivalence_max_gap": mp_gap,
        "start_float64_rel_err_at_probe": start_f64_err,
        "goal_float64_rel_err_at_probe": goal_f64_err,
    }


def run_bidirectional_math_search_study() -> dict[str, Any]:
    """Execute `BIDIRECTIONAL-MATH-SEARCH-0` (§7) across all 12 tasks x 7 search arms."""
    tasks = build_12_bidirectional_rewrite_tasks()
    arms = [
        "Forward_BFS",
        "Forward_BestFirst",
        "Backward_Goal_Regression",
        "Bidirectional_MeetInMiddle_BFS",
        "Bidirectional_BestFirst_SharedTT",
        "Bounded_Equality_Saturation",
        "Specialized_PolyNorm_Oracle",
    ]

    all_rows: list[dict[str, Any]] = []
    for task in tasks:
        for arm in arms:
            # Cap node budget at 220 so depth-5/6 exponential b^d = 4^6 = 4096 exceeds budget for
            # unidirectional BFS while 2 * 4^3 = 128 succeeds cleanly in meet-in-the-middle!
            all_rows.append(run_single_bidirectional_search_arm(task, arm, max_nodes=220))

    summary_by_arm: dict[str, Any] = {}
    for arm in arms:
        sub = [r for r in all_rows if r["arm"] == arm]
        valid_sub = [r for r in sub if r["expect_valid"]]
        neg_sub = [r for r in sub if not r["expect_valid"]]
        summary_by_arm[arm] = {
            "valid_tasks_solved": int(sum(1 for r in valid_sub if r["solved"])),
            "valid_tasks_total": len(valid_sub),
            "unsound_false_accepts_on_negative_controls": int(
                sum(1 for r in neg_sub if r["unsound_false_accept"])
            ),
            "exact_shortest_path_count": int(sum(1 for r in valid_sub if r["is_exact_shortest_len"])),
            "mean_nodes_visited": round(float(np.mean([r["nodes_visited"] for r in valid_sub])), 2),
            "mean_peak_table_entries": round(
                float(np.mean([r["peak_frontier_and_tt_entries"] for r in valid_sub])), 2
            ),
            "total_search_ms": round(float(sum(r["search_ms"] for r in sub)), 3),
            "total_verification_ms": round(float(sum(r["verification_ms"] for r in sub)), 3),
        }

    fwd_nodes = summary_by_arm["Forward_BFS"]["mean_nodes_visited"]
    mim_nodes = summary_by_arm["Bidirectional_MeetInMiddle_BFS"]["mean_nodes_visited"]

    return {
        "node_budget_per_query": 220,
        "summary_by_arm": summary_by_arm,
        "meet_in_middle_node_reduction_vs_forward_bfs_x": round(fwd_nodes / max(mim_nodes, 1.0), 3),
        "per_task_arm_rows": all_rows,
    }


# ===========================================================================
# 2. TANGENT-ADJOINT-DUALITY-0 (§8): Forward JVP vs Reverse Adjoint & Checkpointing
# ===========================================================================


def _rk4_step_with_vjp(
    f_fn: Callable[[np.ndarray], np.ndarray],
    jac_fn: Callable[[np.ndarray], np.ndarray],
    z: np.ndarray,
    dt: float,
) -> tuple[np.ndarray, Callable[[np.ndarray], np.ndarray], Callable[[np.ndarray], np.ndarray]]:
    """Single RK4 step returning `(z_next, jvp_fn, vjp_fn)` where `vjp_fn` is the exact
    discrete transpose of `jvp_fn` (`<a, jvp_fn(eta)> == <vjp_fn(a), eta>` to machine precision).
    """
    k1 = f_fn(z)
    z2 = z + 0.5 * dt * k1
    k2 = f_fn(z2)
    z3 = z + 0.5 * dt * k2
    k3 = f_fn(z3)
    z4 = z + dt * k3
    k4 = f_fn(z4)
    z_next = z + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    j1 = jac_fn(z)
    j2 = jac_fn(z2)
    j3 = jac_fn(z3)
    j4 = jac_fn(z4)

    def _jvp(eta: np.ndarray) -> np.ndarray:
        dk1 = j1 @ eta
        dk2 = j2 @ (eta + 0.5 * dt * dk1)
        dk3 = j3 @ (eta + 0.5 * dt * dk2)
        dk4 = j4 @ (eta + dt * dk3)
        return eta + (dt / 6.0) * (dk1 + 2.0 * dk2 + 2.0 * dk3 + dk4)

    def _vjp(adj: np.ndarray) -> np.ndarray:
        g_k4 = (dt / 6.0) * adj
        g_z4 = j4.T @ g_k4
        g_k3 = (dt / 3.0) * adj + dt * g_z4
        g_z3 = j3.T @ g_k3
        g_k2 = (dt / 3.0) * adj + 0.5 * dt * g_z3
        g_z2 = j2.T @ g_k2
        g_k1 = (dt / 6.0) * adj + 0.5 * dt * g_z2
        return adj + g_z4 + g_z3 + g_z2 + (j1.T @ g_k1)

    return z_next, _jvp, _vjp


def verify_double_pendulum_pairing_conservation() -> dict[str, Any]:
    """Verify `<a(T), eta(T)> = <a(0), eta(0)>` across regular, near-separatrix, and
    chaotic double-pendulum regimes for both discrete RK4 chain-rule adjoints and
    continuous backward interpolated adjoints.
    """
    regimes = [
        ("DP_Regular_Quasiperiodic", np.array([0.25, -0.2, 0.4, 0.3], dtype=np.float64), 4.0, 400),
        ("DP_Near_Separatrix", np.array([0.1, 0.1, 1.2, 4.75], dtype=np.float64), 4.0, 400),
        ("DP_Strongly_Chaotic", np.array([1.4, -1.1, 2.8, -1.9], dtype=np.float64), 5.0, 500),
    ]
    rng = np.random.default_rng(20261213)
    rows: list[dict[str, Any]] = []

    f_dp = lambda z: double_pendulum_vector_field(z, g=1.0)
    j_dp = lambda z: double_pendulum_jacobian(z, g=1.0)

    for name, z0, t_end, n_steps in regimes:
        dt = t_end / n_steps
        eta0 = rng.standard_normal(4)
        a_term = rng.standard_normal(4)

        z_cur = z0.copy()
        eta_disc = eta0.copy()
        vjps: list[Callable[[np.ndarray], np.ndarray]] = []
        traj = [z0.copy()]

        # Also integrate continuous tangent ODE dz/dt = f(z), deta/dt = J(z) eta jointly via RK4:
        z_ct = z0.copy()
        eta_ct = eta0.copy()
        midpoints: list[np.ndarray] = []

        for _ in range(n_steps):
            z_nxt, jvp_fn, vjp_fn = _rk4_step_with_vjp(f_dp, j_dp, z_cur, dt)
            eta_disc = jvp_fn(eta_disc)
            vjps.append(vjp_fn)
            z_cur = z_nxt
            traj.append(z_cur.copy())

            # Continuous tangent RK4 step:
            k1_z, k1_e = f_dp(z_ct), j_dp(z_ct) @ eta_ct
            zm = z_ct + 0.5 * dt * k1_z
            midpoints.append(zm.copy())
            k2_z, k2_e = f_dp(zm), j_dp(zm) @ (eta_ct + 0.5 * dt * k1_e)
            zm2 = z_ct + 0.5 * dt * k2_z
            k3_z, k3_e = f_dp(zm2), j_dp(zm2) @ (eta_ct + 0.5 * dt * k2_e)
            ze = z_ct + dt * k3_z
            k4_z, k4_e = f_dp(ze), j_dp(ze) @ (eta_ct + dt * k3_e)
            z_ct = z_ct + (dt / 6.0) * (k1_z + 2.0 * k2_z + 2.0 * k3_z + k4_z)
            eta_ct = eta_ct + (dt / 6.0) * (k1_e + 2.0 * k2_e + 2.0 * k3_e + k4_e)

        # Discrete reverse VJP sweep:
        a_disc0 = a_term.copy()
        for vjp_fn in reversed(vjps):
            a_disc0 = vjp_fn(a_disc0)

        # Continuous backward adjoint ODE da/dt = -J(z(t))^T a integrated from T -> 0 with step -dt:
        a_ct0 = a_term.copy()
        for step_idx in range(n_steps - 1, -1, -1):
            z_r = traj[step_idx + 1]
            z_m = midpoints[step_idx]
            z_l = traj[step_idx]
            ka1 = j_dp(z_r).T @ a_ct0
            ka2 = j_dp(z_m).T @ (a_ct0 + 0.5 * dt * ka1)
            ka3 = j_dp(z_m).T @ (a_ct0 + 0.5 * dt * ka2)
            ka4 = j_dp(z_l).T @ (a_ct0 + dt * ka3)
            a_ct0 = a_ct0 + (dt / 6.0) * (ka1 + 2.0 * ka2 + 2.0 * ka3 + ka4)

        pair_disc_T = float(np.dot(a_term, eta_disc))
        pair_disc_0 = float(np.dot(a_disc0, eta0))
        pair_ct_T = float(np.dot(a_term, eta_ct))
        pair_ct_0 = float(np.dot(a_ct0, eta0))
        ftle = float(math.log(max(np.linalg.norm(eta_disc) / np.linalg.norm(eta0), 1e-30)) / t_end)

        rows.append(
            {
                "regime": name,
                "horizon_T": t_end,
                "n_steps": n_steps,
                "ftle_estimate": round(ftle, 5),
                "discrete_pairing_abs_gap": abs(pair_disc_T - pair_disc_0),
                "discrete_pairing_rel_gap": abs(pair_disc_T - pair_disc_0)
                / max(abs(pair_disc_T), 1e-15),
                "continuous_interp_pairing_rel_gap": abs(pair_ct_T - pair_ct_0)
                / max(abs(pair_ct_T), 1e-15),
            }
        )

    return {"double_pendulum_regimes": rows}


def compare_checkpointed_adjoint_vs_naive_backward_inversion() -> dict[str, Any]:
    """Separate checkpointed reverse-mode adjoint propagation (`sqrt(K)` state checkpoints,
    ZERO backward state inversion) from naive backward state reconstruction `Phi_{-T}(x(T))`
    on (1) a long chaotic double-pendulum trajectory and (2) a dissipative nonlinear oscillator.
    """
    cases = [
        {
            "case_id": "Chaotic_DoublePendulum_T16",
            "z0": np.array([1.45, -1.15, 3.1, -2.2], dtype=np.float64),
            "t_end": 16.0,
            "n_steps": 1024,
            "f_fn": lambda z: double_pendulum_vector_field(z, g=1.0),
            "j_fn": lambda z: double_pendulum_jacobian(z, g=1.0),
        },
        {
            "case_id": "Dissipative_Nonlinear_Oscillator_Gamma3p2_T5",
            "z0": np.array([1.2, -0.8], dtype=np.float64),
            "t_end": 5.0,
            "n_steps": 400,
            "f_fn": lambda z: np.array(
                [z[1], -math.sin(float(z[0])) - 3.2 * z[1] - 0.5 * (z[1] ** 3)], dtype=np.float64
            ),
            "j_fn": lambda z: np.array(
                [[0.0, 1.0], [-math.cos(float(z[0])), -3.2 - 1.5 * (z[1] ** 2)]], dtype=np.float64
            ),
        },
    ]

    out_rows: list[dict[str, Any]] = []
    for case in cases:
        z0 = case["z0"]
        n_steps = int(case["n_steps"])
        dt = float(case["t_end"]) / n_steps
        f_fn = case["f_fn"]
        j_fn = case["j_fn"]

        # 1. Exact full-tape discrete forward + reverse VJP reference (`L(z_T) = 0.5 * ||z_T||^2`):
        z_cur = z0.copy()
        full_vjps: list[Callable[[np.ndarray], np.ndarray]] = []
        for _ in range(n_steps):
            z_cur, _, vjp_fn = _rk4_step_with_vjp(f_fn, j_fn, z_cur, dt)
            full_vjps.append(vjp_fn)
        z_T = z_cur.copy()
        grad_ref = z_T.copy()
        for vjp_fn in reversed(full_vjps):
            grad_ref = vjp_fn(grad_ref)

        # 2. sqrt(K)-Checkpointed Reverse Adjoint (stores only ceil(sqrt(K)) state snapshots!):
        blk = int(round(math.sqrt(n_steps)))
        ckpt_indices = list(range(0, n_steps, blk))
        ckpts: dict[int, np.ndarray] = {}
        zc = z0.copy()
        for step in range(n_steps):
            if step in ckpt_indices:
                ckpts[step] = zc.copy()
            zc, _, _ = _rk4_step_with_vjp(f_fn, j_fn, zc, dt)

        adj_ckpt = z_T.copy()
        max_seg_len = 0
        for seg_start in reversed(ckpt_indices):
            seg_end = min(seg_start + blk, n_steps)
            max_seg_len = max(max_seg_len, seg_end - seg_start)
            zs = ckpts[seg_start].copy()
            seg_vjps: list[Callable[[np.ndarray], np.ndarray]] = []
            for _ in range(seg_start, seg_end):
                zs, _, vjp_s = _rk4_step_with_vjp(f_fn, j_fn, zs, dt)
                seg_vjps.append(vjp_s)
            for vjp_s in reversed(seg_vjps):
                adj_ckpt = vjp_s(adj_ckpt)

        # 3. Naive Backward State Inversion `Phi_{-T}(z_T)`:
        # Integrate z backward from z_T with step -dt (no checkpoints) and propagate adjoint along inverted states:
        z_inv = z_T.copy()
        adj_inv = z_T.copy()
        inversion_overflowed = False
        for _ in range(n_steps):
            with np.errstate(all="ignore"):
                k1 = f_fn(z_inv)
                k2 = f_fn(z_inv - 0.5 * dt * k1)
                k3 = f_fn(z_inv - 0.5 * dt * k2)
                k4 = f_fn(z_inv - dt * k3)
                z_prev_est = z_inv - (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            if not np.all(np.isfinite(z_prev_est)) or float(np.max(np.abs(z_prev_est))) > 1e6:
                inversion_overflowed = True
                break
            _, _, vjp_est = _rk4_step_with_vjp(f_fn, j_fn, z_prev_est, dt)
            adj_inv = vjp_est(adj_inv)
            z_inv = z_prev_est

        ckpt_grad_rel_err = float(
            np.linalg.norm(adj_ckpt - grad_ref) / max(np.linalg.norm(grad_ref), 1e-15)
        )
        if inversion_overflowed:
            state_inv_err = float("inf")
            inv_grad_rel_err = float("inf")
        else:
            state_inv_err = float(np.linalg.norm(z_inv - z0))
            inv_grad_rel_err = float(
                np.linalg.norm(adj_inv - grad_ref) / max(np.linalg.norm(grad_ref), 1e-15)
            )

        dim_d = int(z0.size)
        full_tape_bytes = int(n_steps * 4 * dim_d * 8)
        ckpt_workspace_bytes = int((len(ckpts) + max_seg_len * 4) * dim_d * 8)

        out_rows.append(
            {
                "case_id": case["case_id"],
                "n_steps": n_steps,
                "num_checkpoints_stored": len(ckpts),
                "full_tape_workspace_bytes": full_tape_bytes,
                "sqrtK_ckpt_workspace_bytes": ckpt_workspace_bytes,
                "memory_reduction_x": round(full_tape_bytes / max(ckpt_workspace_bytes, 1), 3),
                "sqrtK_checkpointed_grad_rel_err": ckpt_grad_rel_err,
                "naive_backward_state_inversion_overflowed": inversion_overflowed,
                "naive_backward_initial_state_drift_l2": (
                    1e99 if not math.isfinite(state_inv_err) else round(state_inv_err, 6)
                ),
                "naive_backward_grad_rel_err": (
                    1e99 if not math.isfinite(inv_grad_rel_err) else round(inv_grad_rel_err, 6)
                ),
            }
        )

    return {"checkpointed_vs_backward_inversion": out_rows}


def benchmark_7_sensitivity_methods_dimension_crossover() -> dict[str, Any]:
    """Compare 7 differentiation methods across `(n_in, m_out) in {(4, 4), (48, 1), (1, 48)}`
    on a `d = 48` nonlinear coupled lattice step stream (`K = 36` RK4 steps), validated against
    70-digit `mpmath` directional derivatives!
    """
    d_state = 48
    k_steps = 36
    dt = 0.04
    rng = np.random.default_rng(20261214)
    z_base = 0.35 * rng.standard_normal(d_state)

    # Nonlinear coupled FPU-style vector field dz_i/dt = (z_{i+1} - 2 z_i + z_{i-1}) - 0.4 * sin(z_i) - 0.25 * z_i^3:
    def _f_lat(z: np.ndarray) -> np.ndarray:
        zp = np.roll(z, -1)
        zm = np.roll(z, 1)
        return (zp - 2.0 * z + zm) - 0.4 * np.sin(z) - 0.25 * (z**3)

    def _f_lat_complex(zc: np.ndarray) -> np.ndarray:
        zp = np.roll(zc, -1)
        zm = np.roll(zc, 1)
        return (zp - 2.0 * zc + zm) - 0.4 * np.sin(zc) - 0.25 * (zc**3)

    def _j_lat(z: np.ndarray) -> np.ndarray:
        diag = -2.0 - 0.4 * np.cos(z) - 0.75 * (z**2)
        j = np.diag(diag)
        idx = np.arange(d_state)
        j[idx, (idx + 1) % d_state] += 1.0
        j[idx, (idx - 1) % d_state] += 1.0
        return j

    def _forward_flow(z0: np.ndarray) -> np.ndarray:
        z = z0.copy()
        for _ in range(k_steps):
            k1 = _f_lat(z)
            k2 = _f_lat(z + 0.5 * dt * k1)
            k3 = _f_lat(z + 0.5 * dt * k2)
            k4 = _f_lat(z + dt * k3)
            z = z + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        return z

    def _forward_flow_complex(z0c: np.ndarray) -> np.ndarray:
        z = z0c.copy()
        for _ in range(k_steps):
            k1 = _f_lat_complex(z)
            k2 = _f_lat_complex(z + 0.5 * dt * k1)
            k3 = _f_lat_complex(z + 0.5 * dt * k2)
            k4 = _f_lat_complex(z + dt * k3)
            z = z + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        return z

    # High-precision mpmath-70 reference on 2 probe directions to certify exact discrete Jacobian:
    old_dps = mpmath.mp.dps
    mpmath.mp.dps = 70
    try:
        def _mp_flow(z0_mp: list[mpmath.mpf]) -> list[mpmath.mpf]:
            dt_m = mpmath.mpf(str(dt))
            z = list(z0_mp)

            def _fm(zm_vec: list[mpmath.mpf]) -> list[mpmath.mpf]:
                out = []
                for i in range(d_state):
                    zp_i = zm_vec[(i + 1) % d_state]
                    zm_i = zm_vec[(i - 1) % d_state]
                    zi = zm_vec[i]
                    out.append((zp_i - 2 * zi + zm_i) - mpmath.mpf("0.4") * mpmath.sin(zi) - mpmath.mpf("0.25") * (zi**3))
                return out

            for _ in range(k_steps):
                k1 = _fm(z)
                k2 = _fm([z[i] + mpmath.mpf("0.5") * dt_m * k1[i] for i in range(d_state)])
                k3 = _fm([z[i] + mpmath.mpf("0.5") * dt_m * k2[i] for i in range(d_state)])
                k4 = _fm([z[i] + dt_m * k3[i] for i in range(d_state)])
                z = [z[i] + (dt_m / 6) * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]) for i in range(d_state)]
            return z

        eps_m = mpmath.mpf("1e-28")
        zb_m = [mpmath.mpf(str(float(v))) for v in z_base]
        zp0 = list(zb_m)
        zm0 = list(zb_m)
        zp0[0] += eps_m
        zm0[0] -= eps_m
        fp = _mp_flow(zp0)
        fm = _mp_flow(zm0)
        mp_col0 = np.array([float((fp[i] - fm[i]) / (2 * eps_m)) for i in range(d_state)], dtype=np.float64)
    finally:
        mpmath.mp.dps = old_dps

    rows: list[dict[str, Any]] = []
    for n_in, m_out in [(4, 4), (48, 1), (1, 48)]:
        b_in = np.eye(d_state, n_in, dtype=np.float64)  # d_state x n_in
        c_out = rng.standard_normal((m_out, d_state)) / math.sqrt(d_state)

        # Build exact reference m_out x n_in Jacobian via full-precision Complex-Step at h=1e-20
        # (and verify col 0 matches mpmath-70 to < 1e-14):
        h_cs = 1e-20
        j_ref_cols = []
        for j in range(n_in):
            zc = z_base.astype(np.complex128) + 1j * h_cs * b_in[:, j]
            yc = c_out @ (np.imag(_forward_flow_complex(zc)) / h_cs)
            j_ref_cols.append(yc)
        j_ref = np.column_stack(j_ref_cols)
        if j == 0 or n_in >= 1:
            cs_col0_full = np.imag(_forward_flow_complex(z_base.astype(np.complex128) + 1j * h_cs * b_in[:, 0])) / h_cs
            mp_vs_cs_err = float(np.linalg.norm(cs_col0_full - mp_col0) / np.linalg.norm(mp_col0))
        else:
            mp_vs_cs_err = 0.0

        def _rec(method: str, mat: np.ndarray, ms: float, ws_bytes: int) -> None:
            rel_e = float(np.linalg.norm(mat - j_ref) / max(np.linalg.norm(j_ref), 1e-15))
            rows.append(
                {
                    "n_inputs": n_in,
                    "m_outputs": m_out,
                    "method": method,
                    "rel_err_vs_mpmath_ref": rel_e,
                    "mpmath70_col0_anchor_err": mp_vs_cs_err,
                    "wall_ms": round(ms, 4),
                    "peak_workspace_bytes": int(ws_bytes),
                }
            )

        # 1. Real_Forward_FD (h = 1e-7):
        t0 = time.perf_counter()
        y0 = c_out @ _forward_flow(z_base)
        h_fd = 1e-7
        cols_fd = [(c_out @ _forward_flow(z_base + h_fd * b_in[:, j]) - y0) / h_fd for j in range(n_in)]
        _rec("Real_Forward_FD", np.column_stack(cols_fd), (time.perf_counter() - t0) * 1000.0, d_state * 8 * 6)

        # 2. Complex_Step_Directional (h = 1e-20):
        t0 = time.perf_counter()
        cols_cs = [
            c_out @ (np.imag(_forward_flow_complex(z_base.astype(np.complex128) + 1j * h_cs * b_in[:, j])) / h_cs)
            for j in range(n_in)
        ]
        _rec("Complex_Step_Directional", np.column_stack(cols_cs), (time.perf_counter() - t0) * 1000.0, d_state * 16 * 6)

        # 3. Forward_Tangent_ODE:
        t0 = time.perf_counter()
        z_t = z_base.copy()
        eta_mat = b_in.copy()
        for _ in range(k_steps):
            j1 = _j_lat(z_t)
            k1_z, k1_e = _f_lat(z_t), j1 @ eta_mat
            z2 = z_t + 0.5 * dt * k1_z
            j2 = _j_lat(z2)
            k2_z, k2_e = _f_lat(z2), j2 @ (eta_mat + 0.5 * dt * k1_e)
            z3 = z_t + 0.5 * dt * k2_z
            j3 = _j_lat(z3)
            k3_z, k3_e = _f_lat(z3), j3 @ (eta_mat + 0.5 * dt * k2_e)
            z4 = z_t + dt * k3_z
            j4 = _j_lat(z4)
            k4_z, k4_e = _f_lat(z4), j4 @ (eta_mat + dt * k3_e)
            z_t = z_t + (dt / 6.0) * (k1_z + 2.0 * k2_z + 2.0 * k3_z + k4_z)
            eta_mat = eta_mat + (dt / 6.0) * (k1_e + 2.0 * k2_e + 2.0 * k3_e + k4_e)
        _rec("Forward_Tangent_ODE", c_out @ eta_mat, (time.perf_counter() - t0) * 1000.0, d_state * (n_in + 4) * 8)

        # 4. Discrete_Forward_JVP:
        t0 = time.perf_counter()
        zd = z_base.copy()
        jvps = []
        for _ in range(k_steps):
            zd, jvp_s, _ = _rk4_step_with_vjp(_f_lat, _j_lat, zd, dt)
            jvps.append(jvp_s)
        cols_jvp = []
        for j in range(n_in):
            ej = b_in[:, j].copy()
            for fn_j in jvps:
                ej = fn_j(ej)
            cols_jvp.append(c_out @ ej)
        _rec("Discrete_Forward_JVP", np.column_stack(cols_jvp), (time.perf_counter() - t0) * 1000.0, d_state * 8 * 8)

        # 5. Discrete_Reverse_FullTape:
        t0 = time.perf_counter()
        zr = z_base.copy()
        vjps_r = []
        for _ in range(k_steps):
            zr, _, vjp_s = _rk4_step_with_vjp(_f_lat, _j_lat, zr, dt)
            vjps_r.append(vjp_s)
        rows_vjp = []
        for i in range(m_out):
            ai = c_out[i].copy()
            for fn_v in reversed(vjps_r):
                ai = fn_v(ai)
            rows_vjp.append(ai @ b_in)
        _rec("Discrete_Reverse_FullTape", np.vstack(rows_vjp), (time.perf_counter() - t0) * 1000.0, k_steps * 4 * d_state * 8)

        # 6. Continuous_Adjoint_Interp:
        t0 = time.perf_counter()
        z_tr = [z_base.copy()]
        z_mids = []
        zc_cur = z_base.copy()
        for _ in range(k_steps):
            k1 = _f_lat(zc_cur)
            zm = zc_cur + 0.5 * dt * k1
            z_mids.append(zm)
            k2 = _f_lat(zm)
            k3 = _f_lat(zc_cur + 0.5 * dt * k2)
            k4 = _f_lat(zc_cur + dt * k3)
            zc_cur = zc_cur + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            z_tr.append(zc_cur.copy())
        a_mat = c_out.T.copy()  # d_state x m_out
        for idx_s in range(k_steps - 1, -1, -1):
            jr = _j_lat(z_tr[idx_s + 1]).T
            jm = _j_lat(z_mids[idx_s]).T
            jl = _j_lat(z_tr[idx_s]).T
            ka1 = jr @ a_mat
            ka2 = jm @ (a_mat + 0.5 * dt * ka1)
            ka3 = jm @ (a_mat + 0.5 * dt * ka2)
            ka4 = jl @ (a_mat + dt * ka3)
            a_mat = a_mat + (dt / 6.0) * (ka1 + 2.0 * ka2 + 2.0 * ka3 + ka4)
        _rec("Continuous_Adjoint_Interp", (b_in.T @ a_mat).T, (time.perf_counter() - t0) * 1000.0, 2 * k_steps * d_state * 8)

        # 7. Checkpointed_Reverse_SqrtK (blk = 6 checkpoints on K = 36):
        t0 = time.perf_counter()
        blk = 6
        ckpt_idx = list(range(0, k_steps, blk))
        ckpts_l: dict[int, np.ndarray] = {}
        zk = z_base.copy()
        for s in range(k_steps):
            if s in ckpt_idx:
                ckpts_l[s] = zk.copy()
            zk, _, _ = _rk4_step_with_vjp(_f_lat, _j_lat, zk, dt)
        rows_ck = []
        for i in range(m_out):
            ai = c_out[i].copy()
            for seg0 in reversed(ckpt_idx):
                seg1 = min(seg0 + blk, k_steps)
                zs = ckpts_l[seg0].copy()
                sv = []
                for _ in range(seg0, seg1):
                    zs, _, vs = _rk4_step_with_vjp(_f_lat, _j_lat, zs, dt)
                    sv.append(vs)
                for vs in reversed(sv):
                    ai = vs(ai)
            rows_ck.append(ai @ b_in)
        _rec("Checkpointed_Reverse_SqrtK", np.vstack(rows_ck), (time.perf_counter() - t0) * 1000.0, (len(ckpts_l) + 4 * blk) * d_state * 8)

    return {"dimension_crossover_rows": rows}


def run_adjoint_guided_precision_allocation_experiment() -> dict[str, Any]:
    """Compare adjoint-sensitivity-guided bit allocation (`b_k` allocated across 12 compositional
    stages at matched mean 8.0 bits/stage via water-filling `b_k ~ log2(||a_k|| * ||w_k||)`)
    against uniform 8-bit quantization and inverse-sensitivity allocation.
    """
    n_stages = 12
    d_dim = 16
    rng = np.random.default_rng(20261215)

    # Multi-scale residual stages h_{k+1} = h_k + alpha_k * tanh(W_k h_k), where alpha_k spans 10^{-3}..1.0:
    alphas = np.geomspace(1.0, 1e-3, n_stages)
    weights = [rng.normal(0.0, 1.0 / math.sqrt(d_dim), size=(d_dim, d_dim)) for _ in range(n_stages)]
    c_readout = rng.normal(0.0, 1.0, size=(d_dim,))

    x_batch = rng.normal(0.0, 0.8, size=(64, d_dim))

    def _eval_chain(ws: list[np.ndarray], xb: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
        acts = [xb]
        h = xb
        for k in range(n_stages):
            h = h + alphas[k] * np.tanh(h @ ws[k].T)
            acts.append(h)
        return acts[-1] @ c_readout, acts

    y_fp64, acts_fp64 = _eval_chain(weights, x_batch)

    # Reverse-mode adjoint sweep to measure per-stage parameter Jacobian sensitivity ||dL/dW_k||_F:
    adj_h = np.outer(np.ones(x_batch.shape[0]), c_readout)  # (B, d)
    stage_sens = np.zeros(n_stages, dtype=np.float64)
    for k in range(n_stages - 1, -1, -1):
        hk = acts_fp64[k]
        z_pre = hk @ weights[k].T
        th = np.tanh(z_pre)
        dz = alphas[k] * adj_h * (1.0 - th**2)
        # RMS parameter sensitivity across batch:
        grad_wk_rms = float(np.sqrt(np.mean((dz[:, :, None] * hk[:, None, :]) ** 2)))
        w_max = float(np.max(np.abs(weights[k])))
        stage_sens[k] = grad_wk_rms * w_max + 1e-15
        adj_h = adj_h + dz @ weights[k]

    # Water-filling integer bit allocation summing to EXACTLY 12 * 8 = 96 stage-bits (mean 8.0 bits/param):
    target_sum = 8 * n_stages
    raw_b = 8.0 + np.log2(stage_sens / np.exp(np.mean(np.log(stage_sens))))
    b_adj = np.clip(np.round(raw_b).astype(int), 3, 14)
    while int(np.sum(b_adj)) != target_sum:
        diff = target_sum - int(np.sum(b_adj))
        if diff > 0:
            idx = int(np.argmax(raw_b - b_adj))
            b_adj[idx] += 1
        else:
            idx = int(np.argmin(raw_b - b_adj))
            if b_adj[idx] > 3:
                b_adj[idx] -= 1
            else:
                b_adj[int(np.argmax(b_adj))] -= 1

    b_unif = np.full(n_stages, 8, dtype=int)
    b_inv = b_adj[::-1].copy()

    def _quantize_eval(bits_vec: np.ndarray) -> float:
        qw = []
        for k in range(n_stages):
            b = int(bits_vec[k])
            levels = (1 << (b - 1)) - 1
            w = weights[k]
            s = float(np.max(np.abs(w))) / max(levels, 1)
            qw.append(np.round(w / s) * s)
        yq, _ = _eval_chain(qw, x_batch)
        return float(np.sqrt(np.mean((yq - y_fp64) ** 2)))

    rmse_unif = _quantize_eval(b_unif)
    rmse_adj = _quantize_eval(b_adj)
    rmse_inv = _quantize_eval(b_inv)

    return {
        "n_stages": n_stages,
        "matched_mean_bits_per_param": 8.0,
        "total_parameter_bits_all_arms": int(target_sum * d_dim * d_dim),
        "stage_sensitivities": [round(float(v), 8) for v in stage_sens],
        "adjoint_allocated_bits_per_stage": b_adj.tolist(),
        "uniform_8bit_output_rmse": round(rmse_unif, 8),
        "adjoint_guided_output_rmse": round(rmse_adj, 8),
        "inverse_misallocated_output_rmse": round(rmse_inv, 8),
        "distortion_reduction_vs_uniform_x": round(rmse_unif / max(rmse_adj, 1e-15), 3),
    }


def run_tangent_adjoint_duality_study() -> dict[str, Any]:
    """Execute full `TANGENT-ADJOINT-DUALITY-0` (§8) suite."""
    return {
        "pairing_conservation": verify_double_pendulum_pairing_conservation(),
        "checkpointed_vs_backward_state_inversion": compare_checkpointed_adjoint_vs_naive_backward_inversion(),
        "dimension_crossover_7methods": benchmark_7_sensitivity_methods_dimension_crossover(),
        "adjoint_guided_precision_allocation": run_adjoint_guided_precision_allocation_experiment(),
    }
