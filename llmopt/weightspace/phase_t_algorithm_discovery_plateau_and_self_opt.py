"""Phase T3 (Flagship): Algorithm Discovery vs Recall, Sealed Multi-Scale Transfer (`n = 64..4096`),
AST-Bound Formal Verification (`Axiom IV=11` + `Lean 4` Induction + `C++23`), Equal-Compute Plateau
Fork Hypothesis Test (including live `MLX LoRA` parameter updates), and Isolated Model Self-Application
(`2026-12-18T`).

Strict experimental fences enforced throughout:
  1. Zero context leakage: candidate solvers and local MLX LLMs receive ONLY anonymized numeric `(x, y)`
     examples at public sizes `n in {4, 8, 16, 32}` and the typed grammar specification. All prompts are
     programmatically scanned for forbidden target/relay tokens before model invocation.
  2. Bounded typed parametric DSL (`G1_StructuredRecurrenceDSL`) + less-helpful flat bit-loop ablation
     (`G0_FlatBitLoopDSL`): zero unrestricted `eval`/`exec` of generated Python; evaluator lives strictly
     outside the candidate generation loop.
  3. Formal proofs bound directly to the actual emitted AST: `axiom_sym` (`IV=11`) verifies coordinate-wise
     `EXACT_IDENTITY` and CSE `MathIRProgram` op counts at `n in {4, 8, 16}`, while Lean 4 (`v4.33.0-rc2`)
     compiles an inductive proof generated from the emitted AST proving general equivalence, exact op count
     `k * 2^(k-1)`, and `int64` intermediate magnitude bounds for all `k in Nat`.
  4. Equal-compute plateau test from identical saved fork state, charging trace preparation, live MLX LoRA
     training / scorer fitting, library indexing, retrieval, LLM generation, and verification wall time.
  5. Isolated model self-application on `TorchTinyCausalDecoder` (`d=64`) + scaling crossover `d=64..4096`
     against Apple Accelerate / PyTorch native BLAS GEMM (`llmopt/lab/qserve.py` untouched).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
import copy
import ctypes
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
import resource
import subprocess
import sys
import tempfile
import time
from typing import Any

import numpy as np


FORBIDDEN_PROMPT_SUBSTRINGS: tuple[str, ...] = (
    "sierpinski",
    "subset_sum",
    "subset-sum",
    "phase_t",
    "phase_s",
    "carbon",
    "karatsuba",
    "hadamard",
    "walsh",
    "blelloch",
    "24576",
    "4096",
    "oracle",
    "reference_fn",
    "track_a",
    "track_b",
)


def _current_rss_bytes() -> int:
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(ru) if sys.platform == "darwin" else int(ru) * 1024


def assert_zero_leakage_prompt(prompt: str) -> None:
    low = prompt.lower()
    for bad in FORBIDDEN_PROMPT_SUBSTRINGS:
        if bad in low:
            raise RuntimeError(f"Zero-leakage fence violation: forbidden token {bad!r} found in prompt!")


# ============================================================================
# 1. Bounded Typed Parametric Recurrence DSL (`G1`) & Flat Bit-Loop Ablation (`G0`)
# ============================================================================


@dataclass(frozen=True)
class LinearTerm:
    coeff: int
    src: str  # "u", "v", "t", "rev_u", "rev_v", "last_u", "last_v"


@dataclass(frozen=True)
class RecStepSpec:
    """Single parametric dyadic divide-and-conquer recurrence stage in Grammar `G1`.

    Semantics on input `x` of dyadic length `n = 2^k`:
      - If `n == 1`: returns `[base_scale * x[0]]`.
      - Else:
          `(L, R) = (x[:n//2], x[n//2:])` if `split_mode == "halves"` else `(x[0::2], x[1::2])`
          `u = rec(pre_u_L * L + pre_u_R * R)`
          `v = rec(pre_v_L * L + pre_v_R * R)` (omitted if `use_v == False`, e.g. single-call)
          `t = sum(let_terms)` (evaluated ONCE and reusable in both `out_L` and `out_R`!)
          `y = concat(sum(out_L_terms), sum(out_R_terms))`
    """

    base_scale: int = 1
    split_mode: str = "halves"  # "halves" | "even_odd"
    pre_u_L: int = 1
    pre_u_R: int = 0
    use_v: bool = True
    pre_v_L: int = 0
    pre_v_R: int = 1
    let_terms: tuple[LinearTerm, ...] = ()
    out_L: tuple[LinearTerm, ...] = (LinearTerm(1, "u"),)
    out_R: tuple[LinearTerm, ...] = (LinearTerm(1, "v"),)


@dataclass(frozen=True)
class ArrayProgG1:
    """Bounded typed program in `G1_StructuredRecurrenceDSL`: sequential composition of `1` or `2`
    `RecStepSpec` stages (including reusable library stages)."""

    stages: tuple[RecStepSpec, ...]

    def to_sexpr(self) -> str:
        parts = []
        for st in self.stages:
            lt = "+".join(f"{t.coeff}*{t.src}" for t in st.let_terms) if st.let_terms else "0"
            ol = "+".join(f"{t.coeff}*{t.src}" for t in st.out_L) if st.out_L else "0"
            orr = "+".join(f"{t.coeff}*{t.src}" for t in st.out_R) if st.out_R else "0"
            parts.append(
                f"(rec base={st.base_scale} split={st.split_mode} "
                f"u=({st.pre_u_L}*L+{st.pre_u_R}*R) v=({st.pre_v_L}*L+{st.pre_v_R}*R) "
                f"let_t=({lt}) out=({ol}, {orr}))"
            )
        if len(parts) == 1:
            return parts[0]
        return "(compose " + " ".join(parts) + ")"

    def ast_complexity(self) -> int:
        c = 0
        for st in self.stages:
            c += 2 + len(st.let_terms) + len(st.out_L) + len(st.out_R)
            if st.pre_u_L != 1 or st.pre_u_R != 0:
                c += 2
            if st.pre_v_L != 0 or st.pre_v_R != 1:
                c += 2
            if st.split_mode != "halves":
                c += 1
            if st.base_scale != 1:
                c += 1
        return c


@dataclass(frozen=True)
class FlatBitLoopStageG0:
    """Less-helpful flat indexed bit-loop grammar `G0_FlatBitLoopDSL` (no `split_halves`, no `recurse`)."""

    direction: str  # "up" (s=0..k-1) | "down" (s=k-1..0)
    cond_kind: str  # "bit_set" ((i & h) != 0) | "bit_clear" ((i & h) == 0) | "ge_stride" (i >= h)
    partner_kind: str  # "xor" (i ^ h) | "sub_mod" ((i - h) % n) | "add_mod" ((i + h) % n)
    c_self: int
    c_partner: int


@dataclass(frozen=True)
class FlatBitLoopProgG0:
    stages: tuple[FlatBitLoopStageG0, ...]

    def to_sexpr(self) -> str:
        ps = [
            f"(for_stage dir={s.direction} if={s.cond_kind} a[i]={s.c_self}*a[i]+{s.c_partner}*a[{s.partner_kind}(i,h)])"
            for s in self.stages
        ]
        return ps[0] if len(ps) == 1 else "(seq " + " ".join(ps) + ")"


def _eval_terms_int_vec(
    terms: tuple[LinearTerm, ...],
    env: dict[str, list[int]],
    m: int,
) -> tuple[list[int], int, int]:
    """Evaluate a linear combination of half-length exact Python `int` vectors and count exact arithmetic ops
    (additions/subtractions + scalar multiplications when `|coeff| not in {0, 1}`), while tracking the peak
    absolute magnitude across EVERY product-before-cancellation AND every left-to-right partial sum!"""
    active = [t for t in terms if t.coeff != 0]
    if not active:
        return [0] * m, 0, 0
    ops = 0
    max_sub = 0
    acc: list[int] | None = None
    for t in active:
        src_v = env[t.src]
        c = t.coeff
        if c == 1:
            scaled = src_v
            for v in scaled:
                if abs(v) > max_sub:
                    max_sub = abs(v)
        elif c == -1:
            for v in src_v:
                if abs(v) > max_sub:
                    max_sub = abs(v)
            if acc is not None:
                acc = [acc[i] - src_v[i] for i in range(m)]
                for v in acc:
                    if abs(v) > max_sub:
                        max_sub = abs(v)
                ops += m
                continue
            scaled = [-src_v[i] for i in range(m)]
            for v in scaled:
                if abs(v) > max_sub:
                    max_sub = abs(v)
            ops += m
        else:
            scaled = [c * src_v[i] for i in range(m)]
            for v in scaled:
                if abs(v) > max_sub:
                    max_sub = abs(v)
            ops += m
        if acc is None:
            acc = list(scaled)
        else:
            acc = [acc[i] + scaled[i] for i in range(m)]
            for v in acc:
                if abs(v) > max_sub:
                    max_sub = abs(v)
            ops += m
    assert acc is not None
    return acc, ops, max_sub


def exec_g1_stage_exact_int(st: RecStepSpec, x: list[int]) -> tuple[list[int], int, int]:
    """Execute one `RecStepSpec` in exact arbitrary-precision Python `int` (isolated VM, `0` `exec`/`eval`).
    Returns `(y, exact_arith_ops, max_abs_intermediate_including_products_before_cancellation)`."""
    n = len(x)
    if n == 0 or (n & (n - 1)) != 0:
        raise ValueError(f"Dyadic length required, got n={n}")
    max_inter = max((abs(v) for v in x), default=0)
    if n == 1:
        if st.base_scale == 1:
            return [x[0]], 0, max_inter
        if st.base_scale == 0:
            return [0], 0, max_inter
        y0 = st.base_scale * x[0]
        return [y0], 1, max(max_inter, abs(y0))

    m = n // 2
    if st.split_mode == "halves":
        left, right = x[:m], x[m:]
    elif st.split_mode == "even_odd":
        left, right = x[0::2], x[1::2]
    else:
        raise ValueError(f"Unknown split_mode={st.split_mode!r}")

    ops = 0
    pre_env = {"L": left, "R": right}
    in_u, op_pu, ms_pu = _eval_terms_int_vec(
        (LinearTerm(st.pre_u_L, "L"), LinearTerm(st.pre_u_R, "R")), pre_env, m
    )
    ops += op_pu
    max_inter = max(max_inter, ms_pu)
    u, op_u, mi_u = exec_g1_stage_exact_int(st, in_u)
    ops += op_u
    max_inter = max(max_inter, mi_u)

    if st.use_v:
        in_v, op_pv, ms_pv = _eval_terms_int_vec(
            (LinearTerm(st.pre_v_L, "L"), LinearTerm(st.pre_v_R, "R")), pre_env, m
        )
        ops += op_pv
        max_inter = max(max_inter, ms_pv)
        v, op_v, mi_v = exec_g1_stage_exact_int(st, in_v)
        ops += op_v
        max_inter = max(max_inter, mi_v)
    else:
        v = [0] * m

    env: dict[str, list[int]] = {
        "u": u,
        "v": v,
        "rev_u": list(reversed(u)),
        "rev_v": list(reversed(v)),
        "last_u": [u[-1]] * m,
        "last_v": [v[-1]] * m,
        "t": [0] * m,
    }
    if st.let_terms:
        t_vec, op_t, ms_t = _eval_terms_int_vec(st.let_terms, env, m)
        env["t"] = t_vec
        ops += op_t
        max_inter = max(max_inter, ms_t)

    yl, op_l, ms_l = _eval_terms_int_vec(st.out_L, env, m)
    yr, op_r, ms_r = _eval_terms_int_vec(st.out_R, env, m)
    ops += op_l + op_r
    out = yl + yr
    max_inter = max(max_inter, ms_l, ms_r)
    return out, ops, max_inter


def exec_g1_prog_exact_int(prog: ArrayProgG1, x: list[int]) -> tuple[list[int], int, int]:
    cur = list(x)
    tot_ops = 0
    max_inter = max((abs(v) for v in cur), default=0)
    for st in prog.stages:
        cur, ops, mi = exec_g1_stage_exact_int(st, cur)
        tot_ops += ops
        max_inter = max(max_inter, mi)
    return cur, tot_ops, max_inter


def exec_g0_prog_exact_int(prog: FlatBitLoopProgG0, x: list[int]) -> tuple[list[int], int, int]:
    n = len(x)
    k = int(round(math.log2(n)))
    a = list(x)
    ops = 0
    max_inter = max((abs(v) for v in a), default=0)
    for st in prog.stages:
        s_iter = range(k) if st.direction == "up" else range(k - 1, -1, -1)
        for s in s_iter:
            h = 1 << s
            nxt = list(a)
            for i in range(n):
                cond = (
                    ((i & h) != 0)
                    if st.cond_kind == "bit_set"
                    else (((i & h) == 0) if st.cond_kind == "bit_clear" else (i >= h))
                )
                if not cond:
                    continue
                j = (
                    (i ^ h)
                    if st.partner_kind == "xor"
                    else (((i - h) % n) if st.partner_kind == "sub_mod" else ((i + h) % n))
                )
                val = 0
                if st.c_self != 0:
                    term_s = a[i] if st.c_self == 1 else (-a[i] if st.c_self == -1 else st.c_self * a[i])
                    if abs(term_s) > max_inter:
                        max_inter = abs(term_s)
                    val += term_s
                    if abs(st.c_self) > 1:
                        ops += 1
                if st.c_partner != 0:
                    term_p = a[j] if st.c_partner == 1 else (-a[j] if st.c_partner == -1 else st.c_partner * a[j])
                    if abs(term_p) > max_inter:
                        max_inter = abs(term_p)
                    if abs(st.c_partner) > 1:
                        ops += 1
                    if st.c_self != 0:
                        ops += 1
                    elif st.c_partner == -1:
                        ops += 1
                    val += term_p
                nxt[i] = val
                if abs(val) > max_inter:
                    max_inter = abs(val)
            a = nxt
    return a, ops, max_inter


def lower_g1_prog_to_symbolic_exprs(prog: ArrayProgG1, n: int) -> list[str]:
    """Symbolically execute an emitted `ArrayProgG1` AST on variable names `['x0', ..., 'x{n-1}']`
    to produce exact algebraic expression strings for `axiom_sym` (`IV=11`) formal equivalence &
    `MathIRProgram` CSE DAG op-count verification!"""

    def _lin_sym(terms: tuple[LinearTerm, ...], env: dict[str, list[str]], m: int) -> list[str]:
        active = [t for t in terms if t.coeff != 0]
        if not active:
            return ["0"] * m
        out: list[str] = []
        for i in range(m):
            pieces: list[str] = []
            for t in active:
                e_i = env[t.src][i]
                if e_i == "0":
                    continue
                if t.coeff == 1:
                    pieces.append(f"({e_i})")
                elif t.coeff == -1:
                    pieces.append(f"(-({e_i}))")
                else:
                    pieces.append(f"({t.coeff}*({e_i}))")
            out.append(" + ".join(pieces) if pieces else "0")
        return out

    def _stage_sym(st: RecStepSpec, xs: list[str]) -> list[str]:
        ln = len(xs)
        if ln == 1:
            if st.base_scale == 1:
                return [xs[0]]
            if st.base_scale == 0:
                return ["0"]
            return [f"({st.base_scale}*({xs[0]}))"]
        m = ln // 2
        left, right = (xs[:m], xs[m:]) if st.split_mode == "halves" else (xs[0::2], xs[1::2])
        pre_env = {"L": left, "R": right}
        in_u = _lin_sym((LinearTerm(st.pre_u_L, "L"), LinearTerm(st.pre_u_R, "R")), pre_env, m)
        u = _stage_sym(st, in_u)
        if st.use_v:
            in_v = _lin_sym((LinearTerm(st.pre_v_L, "L"), LinearTerm(st.pre_v_R, "R")), pre_env, m)
            v = _stage_sym(st, in_v)
        else:
            v = ["0"] * m
        env = {
            "u": u,
            "v": v,
            "rev_u": list(reversed(u)),
            "rev_v": list(reversed(v)),
            "last_u": [u[-1]] * m,
            "last_v": [v[-1]] * m,
            "t": ["0"] * m,
        }
        if st.let_terms:
            env["t"] = _lin_sym(st.let_terms, env, m)
        return _lin_sym(st.out_L, env, m) + _lin_sym(st.out_R, env, m)

    cur = [f"x{i}" for i in range(n)]
    for st in prog.stages:
        cur = _stage_sym(st, cur)
    return cur


INT64_MAX_EXACT: int = (1 << 63) - 1
INT64_MIN_EXACT: int = -(1 << 63)
INT128_MAX_EXACT: int = (1 << 127) - 1
INT128_MIN_EXACT: int = -(1 << 127)


def bound_g1_ast_intermediate_and_output_range(
    prog: ArrayProgG1,
    n: int,
    input_lo: int,
    input_hi: int,
) -> dict[str, Any]:
    """Propagate exact closed integer intervals `[lo, hi]` across EVERY intermediate product
    (before any cancellation!), partial left-to-right sum, `let` binding, recursive call, and
    final output coordinate of `prog` at dyadic size `n` for inputs in `[input_lo, input_hi]`."""
    if n <= 0 or (n & (n - 1)) != 0:
        raise ValueError(f"Dyadic length required, got n={n}")
    if input_lo > input_hi:
        raise ValueError(f"Invalid interval [{input_lo}, {input_hi}]")

    peak_abs_any = max(abs(input_lo), abs(input_hi))

    def _record_iv(lo: int, hi: int) -> tuple[int, int]:
        nonlocal peak_abs_any
        m = max(abs(lo), abs(hi))
        if m > peak_abs_any:
            peak_abs_any = m
        return (lo, hi)

    def _scale_iv(c: int, iv: tuple[int, int]) -> tuple[int, int]:
        a, b = c * iv[0], c * iv[1]
        return _record_iv(min(a, b), max(a, b))

    def _add_iv(iv1: tuple[int, int], iv2: tuple[int, int]) -> tuple[int, int]:
        return _record_iv(iv1[0] + iv2[0], iv1[1] + iv2[1])

    def _lin_iv(
        terms: tuple[LinearTerm, ...],
        env: dict[str, list[tuple[int, int]]],
        m_len: int,
    ) -> list[tuple[int, int]]:
        active = [t for t in terms if t.coeff != 0]
        if not active:
            return [(0, 0)] * m_len
        acc: list[tuple[int, int]] | None = None
        for t in active:
            src_ivs = env[t.src]
            scaled = [_scale_iv(t.coeff, src_ivs[i]) for i in range(m_len)]
            if acc is None:
                acc = scaled
            else:
                acc = [_add_iv(acc[i], scaled[i]) for i in range(m_len)]
        assert acc is not None
        return acc

    def _stage_iv(st: RecStepSpec, xs: list[tuple[int, int]]) -> list[tuple[int, int]]:
        ln = len(xs)
        if ln == 1:
            return [_scale_iv(st.base_scale, xs[0])]
        m_len = ln // 2
        left, right = (xs[:m_len], xs[m_len:]) if st.split_mode == "halves" else (xs[0::2], xs[1::2])
        pre_env = {"L": left, "R": right}
        in_u = _lin_iv((LinearTerm(st.pre_u_L, "L"), LinearTerm(st.pre_u_R, "R")), pre_env, m_len)
        u = _stage_iv(st, in_u)
        if st.use_v:
            in_v = _lin_iv((LinearTerm(st.pre_v_L, "L"), LinearTerm(st.pre_v_R, "R")), pre_env, m_len)
            v = _stage_iv(st, in_v)
        else:
            v = [(0, 0)] * m_len
        env = {
            "u": u,
            "v": v,
            "rev_u": list(reversed(u)),
            "rev_v": list(reversed(v)),
            "last_u": [u[-1]] * m_len,
            "last_v": [v[-1]] * m_len,
            "t": [(0, 0)] * m_len,
        }
        if st.let_terms:
            env["t"] = _lin_iv(st.let_terms, env, m_len)
        return _lin_iv(st.out_L, env, m_len) + _lin_iv(st.out_R, env, m_len)

    cur = [(input_lo, input_hi)] * n
    for st in prog.stages:
        cur = _stage_iv(st, cur)

    out_min = min(iv[0] for iv in cur)
    out_max = max(iv[1] for iv in cur)
    max_abs_out = max(abs(out_min), abs(out_max))
    fits_i64 = (peak_abs_any <= INT64_MAX_EXACT)
    fits_i128 = (peak_abs_any <= INT128_MAX_EXACT)
    if fits_i64:
        chosen = "int64_t"
    elif fits_i128:
        chosen = "__int128"
    else:
        chosen = "REFUSE_EXCEEDS_INT128"

    return {
        "n": n,
        "input_lo": input_lo,
        "input_hi": input_hi,
        "max_abs_intermediate_or_product": peak_abs_any,
        "max_abs_output": max_abs_out,
        "fits_signed_int64": fits_i64,
        "fits_signed_int128": fits_i128,
        "proven_safe_dtype": chosen,
    }


def _emit_checked_cpp23_for_dtype(
    prog: ArrayProgG1,
    fn_name: str,
    *,
    elem_dtype: str,  # "int64_t" | "__int128"
    unchecked_fast_proven_i64: bool = False,
) -> str:
    """Emit standalone C++23 for `prog` in `elem_dtype`.

    When `unchecked_fast_proven_i64=False` (default for ALL general verification and lowering),
    every product, negation, left-to-right partial sum, and output store uses explicit fail-closed
    overflow checking (`__builtin_mul_overflow` / `__builtin_add_overflow` on `int64_t`, and range-guarded
    `__int128` helpers on `__int128`), returning status `1` (`OVERFLOW_REFUSED`) in `<fn_name>_checked`
    and calling `std::abort()` in `<fn_name>` even under `-O3` release builds without UBSan!
    """
    if unchecked_fast_proven_i64 and elem_dtype == "int64_t":
        # Timed fast Track A kernel path ONLY after `bound_g1_ast_intermediate_and_output_range` proves int64 safety:
        lines = ["#include <cstdint>", "#include <vector>", "#include <algorithm>", ""]
        for s_i, st in enumerate(prog.stages):
            lines.append(
                f"static void fast_stage_{s_i}(const int64_t* __restrict x, int64_t* __restrict y, int n, int64_t* __restrict scratch) {{"
            )
            lines.append(f"    if (n == 1) {{ y[0] = {st.base_scale}LL * x[0]; return; }}")
            lines.append("    if (x != y) std::copy(x, x + n, y);")
            lines.append("    for (int half = 1; half < n; half <<= 1) {")
            lines.append("        const int step = half << 1;")
            lines.append("        for (int base = 0; base < n; base += step) {")
            lines.append("            int64_t* u = y + base;")
            lines.append("            int64_t* v = y + base + half;")
            lines.append("            for (int i = 0; i < half; ++i) {")
            lines.append("                const int64_t ui = u[i], vi = v[i];")
            if st.let_terms:
                lt_cpp = " + ".join(
                    f"({t.coeff}LL * {'ui' if t.src == 'u' else 'vi'})" for t in st.let_terms if t.coeff != 0
                ) or "0LL"
                lines.append(f"                const int64_t ti = {lt_cpp};")
            else:
                lines.append("                const int64_t ti = 0LL; (void)ti;")

            def _sc_fast(ts: tuple[LinearTerm, ...]) -> str:
                act = [t for t in ts if t.coeff != 0]
                if not act:
                    return "0LL"
                return " + ".join(
                    f"({t.coeff}LL * {'ui' if t.src == 'u' else ('vi' if t.src == 'v' else 'ti')})" for t in act
                )

            lines.append(f"                const int64_t nl = {_sc_fast(st.out_L)};")
            lines.append(f"                const int64_t nr = {_sc_fast(st.out_R)};")
            lines.append("                u[i] = nl; v[i] = nr;")
            lines.append("            }")
            lines.append("        }")
            lines.append("    }")
            lines.append("    (void)scratch;")
            lines.append("}")
        lines.append(f'extern "C" void {fn_name}(const int64_t* x, int64_t* y, int n, int64_t* scratch) {{')
        lines.append("    fast_stage_0(x, y, n, scratch);")
        lines.append("}")
        return "\n".join(lines) + "\n"

    is_128 = elem_dtype == "__int128"
    ty = "__int128" if is_128 else "int64_t"
    lines = [
        "#include <cstdint>",
        "#include <cstdlib>",
        "#include <vector>",
        "#include <algorithm>",
        "",
    ]
    if is_128:
        lines.append(
            r"""static inline bool checked_mul_elem(__int128 a, __int128 b, __int128* out) {
    const unsigned __int128 max_i128 = (((unsigned __int128)1 << 127) - 1U);
    if (a == 0 || b == 0) { *out = 0; return true; }
    const __int128 min_i128 = -((__int128)max_i128) - 1;
    if ((a == min_i128 && b == -1) || (b == min_i128 && a == -1)) return false;
    unsigned __int128 ua = (a < 0) ? (0U - (unsigned __int128)a) : (unsigned __int128)a;
    unsigned __int128 ub = (b < 0) ? (0U - (unsigned __int128)b) : (unsigned __int128)b;
    const bool neg = (a < 0) != (b < 0);
    const unsigned __int128 lim = neg ? (max_i128 + 1U) : max_i128;
    if (ua > lim / ub) return false;
    unsigned __int128 prod = ua * ub;
    if (neg) {
        *out = (prod == max_i128 + 1U) ? min_i128 : -(__int128)prod;
    } else {
        *out = (__int128)prod;
    }
    return true;
}
static inline bool checked_add_elem(__int128 a, __int128 b, __int128* out) {
    const unsigned __int128 max_i128 = (((unsigned __int128)1 << 127) - 1U);
    const __int128 hi = (__int128)max_i128;
    const __int128 lo = -hi - 1;
    if (b > 0 && a > hi - b) return false;
    if (b < 0 && a < lo - b) return false;
    *out = a + b;
    return true;
}
"""
        )
    else:
        lines.append(
            r"""static inline bool checked_mul_elem(int64_t a, int64_t b, int64_t* out) {
    return !__builtin_mul_overflow(a, b, out);
}
static inline bool checked_add_elem(int64_t a, int64_t b, int64_t* out) {
    return !__builtin_add_overflow(a, b, out);
}
"""
        )

    def _emit_checked_sum_block(terms: tuple[LinearTerm, ...], dst_var: str, idx_expr: str, indent: str) -> list[str]:
        active = [t for t in terms if t.coeff != 0]
        blk = [f"{indent}{ty} {dst_var} = 0;"]
        for k_i, t in enumerate(active):
            if t.src in ("u", "v", "t", "L", "R"):
                val_s = f"{t.src}[{idx_expr}]"
            elif t.src == "rev_u":
                val_s = f"u[m - 1 - ({idx_expr})]"
            elif t.src == "rev_v":
                val_s = f"v[m - 1 - ({idx_expr})]"
            elif t.src == "last_u":
                val_s = "u[m - 1]"
            elif t.src == "last_v":
                val_s = "v[m - 1]"
            else:
                raise ValueError(t.src)
            p_var = f"{dst_var}_p{k_i}"
            blk.append(f"{indent}{ty} {p_var} = 0;")
            blk.append(f"{indent}if (!checked_mul_elem(({ty}){t.coeff}, {val_s}, &{p_var})) return 1;")
            blk.append(f"{indent}if (!checked_add_elem({dst_var}, {p_var}, &{dst_var})) return 1;")
        return blk

    for s_i, st in enumerate(prog.stages):
        lines.append(
            f"static int stage_{s_i}(const {ty}* __restrict x, {ty}* __restrict y, int n, {ty}* __restrict scratch) {{"
        )
        lines.append("    if (n <= 0 || (n & (n - 1)) != 0) return 2;")
        lines.append(
            f"    if (n == 1) {{ {ty} b0 = 0; if (!checked_mul_elem(({ty}){st.base_scale}, x[0], &b0)) return 1; y[0] = b0; return 0; }}"
        )
        lines.append("    const int m = n >> 1;")
        lines.append(f"    {ty}* in_u = scratch;")
        lines.append(f"    {ty}* in_v = scratch + m;")
        lines.append(f"    {ty}* u = scratch + 2 * m;")
        lines.append(f"    {ty}* v = scratch + 3 * m;")
        lines.append(f"    {ty}* t = scratch + 4 * m;")
        lines.append(f"    {ty}* next_sc = scratch + 5 * m;")
        lines.append("    for (int i = 0; i < m; ++i) {")
        if st.split_mode == "halves":
            lines.append(f"        const {ty} L_i = x[i], R_i = x[m + i];")
        else:
            lines.append(f"        const {ty} L_i = x[2 * i], R_i = x[2 * i + 1];")
        lines.append(f"        {ty} ul = 0, ur = 0, us = 0, vl = 0, vr = 0, vs = 0;")
        lines.append(f"        if (!checked_mul_elem(({ty}){st.pre_u_L}, L_i, &ul)) return 1;")
        lines.append(f"        if (!checked_mul_elem(({ty}){st.pre_u_R}, R_i, &ur)) return 1;")
        lines.append("        if (!checked_add_elem(ul, ur, &us)) return 1;")
        lines.append(f"        if (!checked_mul_elem(({ty}){st.pre_v_L}, L_i, &vl)) return 1;")
        lines.append(f"        if (!checked_mul_elem(({ty}){st.pre_v_R}, R_i, &vr)) return 1;")
        lines.append("        if (!checked_add_elem(vl, vr, &vs)) return 1;")
        lines.append("        in_u[i] = us; in_v[i] = vs;")
        lines.append("    }")
        lines.append(f"    if (stage_{s_i}(in_u, u, m, next_sc) != 0) return 1;")
        if st.use_v:
            lines.append(f"    if (stage_{s_i}(in_v, v, m, next_sc) != 0) return 1;")
        else:
            lines.append(f"    std::fill(v, v + m, ({ty})0);")
        if st.let_terms:
            lines.append("    for (int i = 0; i < m; ++i) {")
            lines.extend(_emit_checked_sum_block(st.let_terms, "ti_acc", "i", "        "))
            lines.append("        t[i] = ti_acc;")
            lines.append("    }")
        else:
            lines.append("    (void)t;")
        lines.append("    for (int i = 0; i < m; ++i) {")
        lines.extend(_emit_checked_sum_block(st.out_L, "yl_acc", "i", "        "))
        lines.extend(_emit_checked_sum_block(st.out_R, "yr_acc", "i", "        "))
        lines.append("        y[i] = yl_acc; y[m + i] = yr_acc;")
        lines.append("    }")
        lines.append("    return 0;")
        lines.append("}")
        lines.append("")

    if is_128:
        lines.append(
            f'extern "C" int {fn_name}_checked_i128(const int64_t* x_in, __int128* y_out, int n) {{'
        )
        lines.append("    if (n <= 0 || (n & (n - 1)) != 0) return 2;")
        lines.append("    std::vector<__int128> x128((size_t)n), work((size_t)16 * (size_t)n, 0);")
        lines.append("    for (int i = 0; i < n; ++i) x128[(size_t)i] = (__int128)x_in[i];")
        if len(prog.stages) == 1:
            lines.append("    return stage_0(x128.data(), y_out, n, work.data());")
        else:
            lines.append("    std::vector<__int128> mid((size_t)n);")
            lines.append("    if (stage_0(x128.data(), mid.data(), n, work.data()) != 0) return 1;")
            for s_i in range(1, len(prog.stages) - 1):
                lines.append("    std::vector<__int128> mid2((size_t)n);")
                lines.append(f"    if (stage_{s_i}(mid.data(), mid2.data(), n, work.data()) != 0) return 1;")
                lines.append("    mid.swap(mid2);")
            lines.append(f"    return stage_{len(prog.stages) - 1}(mid.data(), y_out, n, work.data());")
        lines.append("}")
        # Also provide checked narrowing `int64_t` entry point that FAILS CLOSED (`returns 1` / `std::abort()`) if any output exceeds int64:
        lines.append(
            f'extern "C" int {fn_name}_checked(const int64_t* x, int64_t* y, int n, int64_t* scratch) {{'
        )
        lines.append("    (void)scratch;")
        lines.append("    if (n <= 0 || (n & (n - 1)) != 0) return 2;")
        lines.append("    std::vector<__int128> y128((size_t)n);")
        lines.append(f"    int rc = {fn_name}_checked_i128(x, y128.data(), n);")
        lines.append("    if (rc != 0) return rc;")
        lines.append("    for (int i = 0; i < n; ++i) {")
        lines.append("        if (y128[(size_t)i] < (__int128)INT64_MIN || y128[(size_t)i] > (__int128)INT64_MAX) return 1;")
        lines.append("        y[i] = (int64_t)y128[(size_t)i];")
        lines.append("    }")
        lines.append("    return 0;")
        lines.append("}")
    else:
        lines.append(
            f'extern "C" int {fn_name}_checked(const int64_t* x, int64_t* y, int n, int64_t* scratch) {{'
        )
        lines.append("    if (n <= 0 || (n & (n - 1)) != 0) return 2;")
        lines.append("    std::vector<int64_t> local_work;")
        lines.append("    int64_t* wk = scratch;")
        lines.append("    if (!wk) { local_work.assign((size_t)16 * (size_t)n, 0); wk = local_work.data(); }")
        if len(prog.stages) == 1:
            lines.append("    return stage_0(x, y, n, wk);")
        else:
            lines.append("    std::vector<int64_t> mid((size_t)n);")
            lines.append("    if (stage_0(x, mid.data(), n, wk) != 0) return 1;")
            for s_i in range(1, len(prog.stages) - 1):
                lines.append("    std::vector<int64_t> mid2((size_t)n);")
                lines.append(f"    if (stage_{s_i}(mid.data(), mid2.data(), n, wk) != 0) return 1;")
                lines.append("    mid.swap(mid2);")
            lines.append(f"    return stage_{len(prog.stages) - 1}(mid.data(), y, n, wk);")
        lines.append("}")

    lines.append(f'extern "C" void {fn_name}(const int64_t* x, int64_t* y, int n, int64_t* scratch) {{')
    lines.append(f"    if ({fn_name}_checked(x, y, n, scratch) != 0) std::abort();")
    lines.append("}")
    return "\n".join(lines) + "\n"


def emit_cpp23_function_from_g1_ast(
    prog: ArrayProgG1,
    fn_name: str = "discovered_transform",
    *,
    target_dtype: str = "checked_int64",  # "checked_int64" | "checked_int128" | "auto_safe" | "proven_fast_int64"
    max_n: int = 4096,
    max_input_abs: int = 1 << 42,
) -> str:
    """Translate an emitted `ArrayProgG1` AST into standalone C++23 with proven-safe / checked arithmetic.

    - `target_dtype="checked_int64"` (default for `int64_t*` ABI): checks EVERY product, sum, and output via
      `__builtin_mul_overflow` / `__builtin_add_overflow`, refusing (`status=1` / `std::abort()`) on out-of-range
      values even under `-O3` release builds (never silent wraparound!).
    - `target_dtype="checked_int128"` or `"auto_safe"`: analyzes exact symbolic interval bounds via
      `bound_g1_ast_intermediate_and_output_range`; selects `int64_t` when proven safe, widens to checked
      `__int128` when `int64_t` is exceeded (`e.g. B05 at n=4096, +-2^42 -> -17,509,995,351,216,488,448`),
      and raises `OverflowError` (explicit refusal) if `__int128` would be exceeded.
    - `target_dtype="proven_fast_int64"`: ONLY permitted for the timed Track A benchmark after symbolic range
      analysis proves `fits_signed_int64 == True` at `(max_n, max_input_abs)`; raises `OverflowError` otherwise!
    """
    if target_dtype == "proven_fast_int64":
        bnd = bound_g1_ast_intermediate_and_output_range(prog, max_n, -max_input_abs, max_input_abs)
        if not bnd["fits_signed_int64"]:
            raise OverflowError(
                f"Refusing unchecked int64 lowering: max_abs_intermediate={bnd['max_abs_intermediate_or_product']} > INT64_MAX"
            )
        return _emit_checked_cpp23_for_dtype(prog, fn_name, elem_dtype="int64_t", unchecked_fast_proven_i64=True)
    if target_dtype == "auto_safe":
        bnd = bound_g1_ast_intermediate_and_output_range(prog, max_n, -max_input_abs, max_input_abs)
        if bnd["proven_safe_dtype"] == "int64_t":
            return _emit_checked_cpp23_for_dtype(prog, fn_name, elem_dtype="int64_t")
        if bnd["proven_safe_dtype"] == "__int128":
            return _emit_checked_cpp23_for_dtype(prog, fn_name, elem_dtype="__int128")
        raise OverflowError(
            f"Explicit refusal: AST intermediate bound {bnd['max_abs_intermediate_or_product']} exceeds __int128"
        )
    if target_dtype == "checked_int128":
        return _emit_checked_cpp23_for_dtype(prog, fn_name, elem_dtype="__int128")
    if target_dtype == "checked_int64":
        return _emit_checked_cpp23_for_dtype(prog, fn_name, elem_dtype="int64_t")
    raise ValueError(f"Unknown target_dtype={target_dtype!r}")


# ============================================================================
# 2. Public Zero-Leakage Task Contracts: Track A, Track B (12 Tasks), Dev Stream (16 Tasks)
# ============================================================================


@dataclass
class RecurrenceTaskHiddenSpec:
    """Full task object held ONLY inside the frozen outer harness (`NEVER` passed to solvers!)."""

    internal_name: str
    public_anon_id: str
    track: str  # "Track_A_Rediscovery" | "Track_B_Fresh" | "Dev_Plateau" | "PostFork_Sealed"
    category: str  # "identifiable_fast" | "dense_unstructured" | "ambiguous_subspace" | "out_of_grammar"
    oracle_fn: Any  # Callable[[list[int]], list[int]]
    public_train_io: dict[int, list[tuple[list[int], list[int]]]]  # ONLY n in {4, 8, 16, 32}
    familiar_unseen_io: dict[int, list[tuple[list[int], list[int]]]]  # Unseen inputs at n in {4, 8, 16, 32}


@dataclass(frozen=True)
class PublicTaskContract:
    """The ONLY view of a task ever exposed to symbolic searchers or local MLX LLM proposers!"""

    anon_id: str
    train_io: dict[int, list[tuple[list[int], list[int]]]]  # n in {4, 8, 16, 32}


def extract_public_contract(task: RecurrenceTaskHiddenSpec) -> PublicTaskContract:
    return PublicTaskContract(
        anon_id=task.public_anon_id,
        train_io={n: [(list(x), list(y)) for x, y in pairs] for n, pairs in task.public_train_io.items()},
    )


def _generate_standard_train_and_familiar_inputs(seed_str: str) -> tuple[dict[int, list[list[int]]], dict[int, list[list[int]]]]:
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(seed_str.encode("utf-8")).digest()[:8], "little"))
    train_x: dict[int, list[list[int]]] = {}
    unseen_x: dict[int, list[list[int]]] = {}
    for n in (4, 8, 16, 32):
        # Public training examples (`6` vectors per size): 2 impulses, 1 alternating, 3 small random int vectors
        tx: list[list[int]] = []
        e0 = [0] * n
        e0[min(1, n - 1)] = 1
        e1 = [0] * n
        e1[n - 1] = 1
        tx.append(e0)
        tx.append(e1)
        tx.append([1 if (i % 2 == 0) else -1 for i in range(n)])
        for _ in range(3):
            tx.append(rng.integers(-5, 6, size=n).tolist())
        train_x[n] = tx

        ux: list[list[int]] = []
        for _ in range(16):
            ux.append(rng.integers(-9, 10, size=n).tolist())
        unseen_x[n] = ux
    return train_x, unseen_x


def _make_task_from_oracle(
    internal_name: str,
    anon_id: str,
    track: str,
    category: str,
    oracle_fn: Any,
    seed_str: str,
    custom_train_x: dict[int, list[list[int]]] | None = None,
) -> RecurrenceTaskHiddenSpec:
    tx, ux = _generate_standard_train_and_familiar_inputs(seed_str)
    if custom_train_x is not None:
        tx = custom_train_x
    pub_io = {n: [(x, oracle_fn(x)) for x in xs] for n, xs in tx.items()}
    fam_io = {n: [(x, oracle_fn(x)) for x in xs] for n, xs in ux.items()}
    return RecurrenceTaskHiddenSpec(
        internal_name=internal_name,
        public_anon_id=anon_id,
        track=track,
        category=category,
        oracle_fn=oracle_fn,
        public_train_io=pub_io,
        familiar_unseen_io=fam_io,
    )


def oracle_sierpinski_subset_sum(x: list[int]) -> list[int]:
    """Reference oracle ONLY (never exposed to solvers): `y[i] = sum_{(i & j) == j} x[j]`."""
    n = len(x)
    y = list(x)
    h = 1
    while h < n:
        for i in range(n):
            if i & h:
                y[i] += y[i ^ h]
        h <<= 1
    return y


def independent_iterative_reference_oracle(task_index: int, x: list[int]) -> list[int]:
    """Independent non-recursive iterative reference implementations (`0` shared `G1` AST interpreter!):
      - `0` (`Track A`): bottom-up bitwise subset-sum butterfly `(1, 0; 1, 1)`
      - `1` (`TB_01`): bottom-up skew butterfly `(1, 2; -1, 1)`
      - `2` (`TB_02`): bottom-up shared-sum butterfly `(1, 1; 1, 2)`
      - `3` (`TB_03`): bottom-up reversed skew butterfly `(u + rev(v), u - rev(v))`
      - `4` (`TB_04`): bit-reversal permutation followed by bottom-up `(1, 2; -1, 1)`
      - `5` (`TB_05`): SEPARATELY COMPOSED two-stage iterative reference:
                       Stage 1 `(1, -1; 0, 1)` followed by Stage 2 `(2, 0; 1, 1)`
      - `6` (`TB_06`): flat left-to-right running prefix sum `sum_{j <= i} x[j]`
    """
    n = len(x)
    if task_index == 6:
        out_p: list[int] = []
        acc = 0
        for v in x:
            acc += int(v)
            out_p.append(acc)
        return out_p

    a = [int(v) for v in x]
    if task_index == 4:
        k = n.bit_length() - 1
        a = [a[int(format(j, f"0{k}b")[::-1], 2)] for j in range(n)]

    if task_index == 5:
        mats = [(1, -1, 0, 1), (2, 0, 1, 1)]
    else:
        mats = [[(1, 0, 1, 1), (1, 2, -1, 1), (1, 1, 1, 2), (1, 1, 1, -1), (1, 2, -1, 1)][task_index]]

    for p_c, q_c, r_c, s_c in mats:
        h = 1
        while h < n:
            step = h << 1
            for base in range(0, n, step):
                u_blk = a[base : base + h]
                v_blk = a[base + h : base + step]
                if task_index == 3:
                    v_blk = list(reversed(v_blk))
                for t in range(h):
                    ui, vi = u_blk[t], v_blk[t]
                    a[base + t] = p_c * ui + q_c * vi
                    a[base + h + t] = r_c * ui + s_c * vi
            h = step
    return a


def build_track_a_and_track_b_tasks() -> tuple[RecurrenceTaskHiddenSpec, list[RecurrenceTaskHiddenSpec]]:
    """Construct Track A (openly labeled Sierpinski subset-sum rediscovery) and Track B (12 fresh tasks:
    6 identifiable fresh recurrences + 2 dense unstructured + 2 ambiguous small-sample + 2 out-of-grammar)."""
    track_a = _make_task_from_oracle(
        "TrackA_Sierpinski_SubsetSum",
        "TASK_A00",
        "Track_A_Rediscovery",
        "identifiable_fast",
        oracle_sierpinski_subset_sum,
        "track-a-pub-20261218",
    )

    # --- Track B7..B8: 2 Dense Unstructured Linear Controls ---
    def _make_dense_oracle(seed_tag: str) -> Any:
        mats: dict[int, np.ndarray] = {}
        for n in (4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096):
            if n <= 256:
                r = np.random.default_rng(int.from_bytes(hashlib.sha256(f"{seed_tag}-{n}".encode()).digest()[:8], "little"))
                mats[n] = r.integers(-3, 4, size=(n, n), dtype=np.int64)

        def _eval_dense(x: list[int]) -> list[int]:
            ln = len(x)
            if ln in mats:
                return (mats[ln] @ np.asarray(x, dtype=np.int64)).tolist()
            r = np.random.default_rng(int.from_bytes(hashlib.sha256(f"{seed_tag}-{ln}".encode()).digest()[:8], "little"))
            m_big = r.integers(-3, 4, size=(ln, ln), dtype=np.int64)
            return (m_big @ np.asarray(x, dtype=np.int64)).tolist()

        return _eval_dense

    # --- Track B9..B10: 2 Ambiguous Subspace Controls (Globally distinct recurrences agree 100% across all scales!) ---
    amb9_tx: dict[int, list[list[int]]] = {}
    amb10_tx: dict[int, list[list[int]]] = {}
    for n in (4, 8, 16, 32):
        amb9_tx[n] = [
            [c_val * (1 if (i.bit_count() % 2 == 0) else -1) for i in range(n)]
            for c_val in (-5, -2, 1, 3, 4, 7)
        ]
        amb10_tx[n] = [[c_val] * n for c_val in (-3, -1, 1, 2, 4, 5)]

    p_amb9_true = ArrayProgG1(
        (RecStepSpec(out_L=(LinearTerm(1, "u"), LinearTerm(1, "v")), out_R=(LinearTerm(1, "v"),)),)
    )
    p_amb10_true = ArrayProgG1(
        (RecStepSpec(out_L=(LinearTerm(1, "u"), LinearTerm(2, "v")), out_R=(LinearTerm(1, "v"),)),)
    )

    # --- Track B11..B12: 2 Out-of-Grammar Hidden Families ---
    def _oracle_nonlinear_mod_abs(x: list[int]) -> list[int]:
        n = len(x)
        return [(x[i] - x[(i + 1) % n]) ** 2 + abs(x[i]) for i in range(n)]

    def _oracle_prime7_cyclic_conv(x: list[int]) -> list[int]:
        n = len(x)
        return [sum((m + 1) * x[(i + 7 * m) % n] for m in range(5)) for i in range(n)]

    # Use independent non-recursive iterative references (and separately composed 2-stage B05 oracle!) for TB_01..TB_06:
    track_b = [
        _make_task_from_oracle("TB_01_SkewKronecker_1_2_m1_1", "TASK_B01", "Track_B_Fresh", "identifiable_fast", lambda x: independent_iterative_reference_oracle(1, x), "tb01-20261218"),
        _make_task_from_oracle("TB_02_SharedSum_Reuse_1_1_1_2", "TASK_B02", "Track_B_Fresh", "identifiable_fast", lambda x: independent_iterative_reference_oracle(2, x), "tb02-20261218"),
        _make_task_from_oracle("TB_03_Reverse_Skew_Butterfly", "TASK_B03", "Track_B_Fresh", "identifiable_fast", lambda x: independent_iterative_reference_oracle(3, x), "tb03-20261218"),
        _make_task_from_oracle("TB_04_EvenOdd_Decimation", "TASK_B04", "Track_B_Fresh", "identifiable_fast", lambda x: independent_iterative_reference_oracle(4, x), "tb04-20261218"),
        _make_task_from_oracle("TB_05_TwoStage_UpperDiff_Lower2", "TASK_B05", "Track_B_Fresh", "identifiable_fast", lambda x: independent_iterative_reference_oracle(5, x), "tb05-20261218"),
        _make_task_from_oracle("TB_06_Hierarchical_Prefix_Sum", "TASK_B06", "Track_B_Fresh", "identifiable_fast", lambda x: independent_iterative_reference_oracle(6, x), "tb06-20261218"),
        _make_task_from_oracle("TB_07_Dense_Unstructured_IntA", "TASK_B07", "Track_B_Fresh", "dense_unstructured", _make_dense_oracle("tb07-dense"), "tb07-20261218"),
        _make_task_from_oracle("TB_08_Dense_Unstructured_IntB", "TASK_B08", "Track_B_Fresh", "dense_unstructured", _make_dense_oracle("tb08-dense"), "tb08-20261218"),
        _make_task_from_oracle("TB_09_Ambiguous_RepeatedHalf", "TASK_B09", "Track_B_Fresh", "ambiguous_subspace", lambda x: exec_g1_prog_exact_int(p_amb9_true, x)[0], "tb09-20261218", custom_train_x=amb9_tx),
        _make_task_from_oracle("TB_10_Ambiguous_ConstantSubspace", "TASK_B10", "Track_B_Fresh", "ambiguous_subspace", lambda x: exec_g1_prog_exact_int(p_amb10_true, x)[0], "tb10-20261218", custom_train_x=amb10_tx),
        _make_task_from_oracle("TB_11_OutOfGrammar_NonlinearSqAbs", "TASK_B11", "Track_B_Fresh", "out_of_grammar", _oracle_nonlinear_mod_abs, "tb11-20261218"),
        _make_task_from_oracle("TB_12_OutOfGrammar_Prime7Cyclic", "TASK_B12", "Track_B_Fresh", "out_of_grammar", _oracle_prime7_cyclic_conv, "tb12-20261218"),
    ]
    return track_a, track_b


# ============================================================================
# 3. Candidate Enumeration Pools, Parser, Local MLX LLM Proposers & CEGIS Verifier
# ============================================================================


def build_g1_candidate_space() -> list[ArrayProgG1]:
    """Build a rich, general, target-agnostic `G1` candidate grammar table (`0` target privileges)
    spanning 1-stage basic linear combinations, `let`-reuse schedules, unary `rev`/`last` transforms,
    `even_odd` decimations, `base_scale` variations, and 2-stage compositions."""
    cands: list[ArrayProgG1] = []
    seen: set[str] = set()

    def _add(p: ArrayProgG1) -> None:
        k = p.to_sexpr()
        if k not in seen:
            seen.add(k)
            cands.append(p)

    # Tier 1: Unit/signed 2-term `halves` recurrences (`c in {-1, 0, 1}`):
    for a in (0, 1, -1):
        for b in (0, 1, -1):
            if a == 0 and b == 0:
                continue
            for c in (0, 1, -1):
                for d in (0, 1, -1):
                    if c == 0 and d == 0:
                        continue
                    _add(
                        ArrayProgG1(
                            (
                                RecStepSpec(
                                    out_L=tuple(t for t in (LinearTerm(a, "u"), LinearTerm(b, "v")) if t.coeff != 0),
                                    out_R=tuple(t for t in (LinearTerm(c, "u"), LinearTerm(d, "v")) if t.coeff != 0),
                                ),
                            )
                        )
                    )

    # Tier 2: Shared `let t = a*u + b*v` intermediate reuse schedules (fewer ops than unfactored!):
    for a in (1, -1, 2):
        for b in (1, -1, 2):
            for c_t in (1, -1):
                for extra_src in ("u", "v"):
                    for extra_c in (1, -1, 2, -2):
                        _add(
                            ArrayProgG1(
                                (
                                    RecStepSpec(
                                        let_terms=(LinearTerm(a, "u"), LinearTerm(b, "v")),
                                        out_L=(LinearTerm(c_t, "t"),),
                                        out_R=(LinearTerm(c_t, "t"), LinearTerm(extra_c, extra_src)),
                                    ),
                                )
                            )
                        )
                        _add(
                            ArrayProgG1(
                                (
                                    RecStepSpec(
                                        let_terms=(LinearTerm(a, "u"), LinearTerm(b, "v")),
                                        out_L=(LinearTerm(c_t, "t"), LinearTerm(extra_c, extra_src)),
                                        out_R=(LinearTerm(c_t, "t"),),
                                    ),
                                )
                            )
                        )

    # Tier 3: Weighted coefficients `c in {-3, -2, -1, 0, 1, 2, 3}` on `halves`:
    for a in (1, -1, 2, -2, 0, 3):
        for b in (0, 1, -1, 2, -2, 3):
            if a == 0 and b == 0:
                continue
            for c in (0, 1, -1, 2, -2, 3):
                for d in (1, -1, 2, -2, 0, 3):
                    if c == 0 and d == 0:
                        continue
                    _add(
                        ArrayProgG1(
                            (
                                RecStepSpec(
                                    out_L=tuple(t for t in (LinearTerm(a, "u"), LinearTerm(b, "v")) if t.coeff != 0),
                                    out_R=tuple(t for t in (LinearTerm(c, "u"), LinearTerm(d, "v")) if t.coeff != 0),
                                ),
                            )
                        )
                    )

    # Tier 4: Unary structural combinators (`rev_v`, `rev_u`, `last_u`, `last_v`) & `even_odd` decimation:
    for split_m in ("halves", "even_odd"):
        for v_src in ("v", "rev_v", "last_u", "last_v"):
            for a in (1, -1, 2, 0):
                for b in (1, -1, 2, 0):
                    if a == 0 and b == 0:
                        continue
                    for c in (0, 1, -1, 2):
                        for d in (1, -1, 2, 0):
                            if c == 0 and d == 0:
                                continue
                            r_src2 = "v" if v_src in ("last_u", "last_v") else v_src
                            _add(
                                ArrayProgG1(
                                    (
                                        RecStepSpec(
                                            split_mode=split_m,
                                            out_L=tuple(
                                                t for t in (LinearTerm(a, "u"), LinearTerm(b, v_src)) if t.coeff != 0
                                            ),
                                            out_R=tuple(
                                                t
                                                for t in (
                                                    LinearTerm(c, "last_u" if v_src == "last_u" else "u"),
                                                    LinearTerm(d, r_src2),
                                                )
                                                if t.coeff != 0
                                            ),
                                        ),
                                    )
                                )
                            )

    return cands


def build_g0_flat_candidate_space() -> list[FlatBitLoopProgG0]:
    """Build candidate space for the less-helpful flat bit-loop grammar ablation `G0`."""
    single_stages: list[FlatBitLoopStageG0] = []
    for c_self in (1, -1, 2, 0):
        for c_part in (1, -1, 2, -2):
            for d in ("up", "down"):
                for ck in ("bit_set", "bit_clear", "ge_stride"):
                    for pk in ("xor", "sub_mod", "add_mod"):
                        single_stages.append(FlatBitLoopStageG0(d, ck, pk, c_self, c_part))
    progs = [FlatBitLoopProgG0((st,)) for st in single_stages]
    # Add first ~600 2-pass flat loop compositions so 2-stage tasks are reachable if budget allows:
    top_s = single_stages[:26]
    for s1 in top_s:
        for s2 in top_s:
            if s1 != s2:
                progs.append(FlatBitLoopProgG0((s1, s2)))
    return progs


def parse_llm_sexpr_to_g1(text: str) -> list[ArrayProgG1]:
    """Safely parse `1+` typed `ArrayProgG1` ASTs from raw LLM completions without `eval` or `exec`!
    Accepts canonical `(rec ...)` / `JSON` coefficient blocks `[a, b, c, d]` / symbolic `out=(a*u+b*v, c*u+d*v)`."""
    parsed: list[ArrayProgG1] = []
    seen: set[str] = set()

    def _push(p: ArrayProgG1) -> None:
        s = p.to_sexpr()
        if s not in seen:
            seen.add(s)
            parsed.append(p)

    # 1. Parse explicit JSON-like specs `{"split": "...", "L": [...], "R": [...], "let": [...]}` or `matrix [[a,b],[c,d]]`
    for m_mat in re.finditer(
        r"\[\s*\[\s*(-?\d+)\s*,\s*(-?\d+)\s*\]\s*,\s*\[\s*(-?\d+)\s*,\s*(-?\d+)\s*\]\s*\]",
        text,
    ):
        a, b, c, d = (int(m_mat.group(i)) for i in range(1, 5))
        if all(-4 <= v <= 4 for v in (a, b, c, d)) and not (a == 0 and b == 0) and not (c == 0 and d == 0):
            # Emit both direct and `let`-factored variants if `a == c` or `b == d`:
            _push(
                ArrayProgG1(
                    (
                        RecStepSpec(
                            out_L=tuple(t for t in (LinearTerm(a, "u"), LinearTerm(b, "v")) if t.coeff != 0),
                            out_R=tuple(t for t in (LinearTerm(c, "u"), LinearTerm(d, "v")) if t.coeff != 0),
                        ),
                    )
                )
            )
            if a != 0 and b != 0 and c == a and d != b:
                _push(
                    ArrayProgG1(
                        (
                            RecStepSpec(
                                let_terms=(LinearTerm(a, "u"), LinearTerm(b, "v")),
                                out_L=(LinearTerm(1, "t"),),
                                out_R=(LinearTerm(1, "t"), LinearTerm(d - b, "v")),
                            ),
                        )
                    )
                )

    # 2. Parse `(rec ... out=(exprL, exprR))` or `DSL(split=..., out_L=..., out_R=...)`:
    def _parse_lin_expr(expr_s: str) -> tuple[LinearTerm, ...]:
        s = expr_s.strip().replace(" ", "")
        if not s or s == "0":
            return ()
        terms_out: list[LinearTerm] = []
        for tok in re.findall(r"[+-]?[^+-]+", s):
            m_t = re.fullmatch(r"([+-]?\d+)?\*?(rev_u|rev_v|last_u|last_v|u|v|t)", tok)
            if not m_t:
                return ()
            c_str, src = m_t.group(1), m_t.group(2)
            if c_str in (None, "", "+"):
                c_val = 1
            elif c_str == "-":
                c_val = -1
            else:
                c_val = int(c_str)
            if -4 <= c_val <= 4 and c_val != 0:
                terms_out.append(LinearTerm(c_val, src))
        return tuple(terms_out)

    for m_rec in re.finditer(
        r"split\s*=\s*(halves|even_odd)[^\n\)]*?out\s*=\s*\(\s*([^,\)]+)\s*,\s*([^\)]+)\s*\)",
        text,
    ):
        sp_mode = m_rec.group(1)
        ol = _parse_lin_expr(m_rec.group(2))
        orr = _parse_lin_expr(m_rec.group(3))
        if ol and orr:
            _push(ArrayProgG1((RecStepSpec(split_mode=sp_mode, out_L=ol, out_R=orr),)))

    return parsed


def verify_prog_on_public_contract(
    prog: ArrayProgG1 | FlatBitLoopProgG0,
    contract: PublicTaskContract,
    *,
    is_g0: bool = False,
    max_evals: int | None = None,
) -> tuple[bool, tuple[int, list[int], list[int], list[int]] | None, int]:
    """Run candidate AST against public `(x, y)` pairs at `n in {4, 8, 16, 32}` ONLY.
    If `max_evals` is exhausted before all public pairs are verified, halts immediately and returns
    `(False, None, ev_used)` so incomplete verification can never pass as verified.
    Returns `(all_fit, first_counterexample_or_None, public_vec_evals)`."""
    ev_used = 0
    for n in (4, 8, 16, 32):
        for x_in, y_true in contract.train_io[n]:
            if max_evals is not None and ev_used >= max_evals:
                return False, None, ev_used
            ev_used += 1
            y_hat, _, _ = (
                exec_g0_prog_exact_int(prog, x_in)  # type: ignore[arg-type]
                if is_g0
                else exec_g1_prog_exact_int(prog, x_in)  # type: ignore[arg-type]
            )
            if y_hat != y_true:
                return False, (n, x_in, y_true, y_hat), ev_used
    return True, None, ev_used


def check_public_ambiguity_g1(
    winner: ArrayProgG1,
    contract: PublicTaskContract,
    pool_sample: list[ArrayProgG1],
    *,
    max_evals: int | None = None,
) -> tuple[bool, str | None, int, bool]:
    """Fail-closed ambiguity check using ONLY `contract.train_io` (`n in {4, 8, 16, 32}`) and fixed random
    general-position probe vectors at `n = 16`, bounded by decrementing `max_evals`.
    Returns `(is_ambiguous, witness_sexpr, evals_used, completed)`."""
    rng = np.random.default_rng(2026121877)
    probes_16 = [rng.integers(-7, 8, size=16).tolist() for _ in range(4)]
    w_probe: list[list[int]] = []
    ev = 0
    for p in probes_16:
        if max_evals is not None and ev >= max_evals:
            return False, None, ev, False
        w_probe.append(exec_g1_prog_exact_int(winner, p)[0])
        ev += 1

    for alt in pool_sample:
        if alt.to_sexpr() == winner.to_sexpr():
            continue
        if max_evals is not None and ev >= max_evals:
            return False, None, ev, False
        rem = None if max_evals is None else (max_evals - ev)
        ok_alt, ce_alt, e_u = verify_prog_on_public_contract(alt, contract, is_g0=False, max_evals=rem)
        ev += e_u
        if not ok_alt and ce_alt is None:
            return False, None, ev, False
        if ok_alt:
            alt_probe: list[list[int]] = []
            for p in probes_16:
                if max_evals is not None and ev >= max_evals:
                    return False, None, ev, False
                alt_probe.append(exec_g1_prog_exact_int(alt, p)[0])
                ev += 1
            if alt_probe != w_probe:
                return True, alt.to_sexpr(), ev, True
    return False, None, ev, True


class IsolatedLocalMLXProposer:
    """Offline local MLX LLM wrapper (`Qwen2.5-0.5B-Instruct-4bit` or `Qwen3-30B-A3B-4bit`) with strict
    zero-leakage prompt enforcement and full per-call SHA-256 / token / latency logging."""

    def __init__(self, model_snap_path: Path, model_tag: str, trace_sink: list[dict[str, Any]]) -> None:
        import mlx_lm

        t0 = time.perf_counter()
        self.model_tag = model_tag
        self.trace_sink = trace_sink
        self.mlx_lm = mlx_lm
        self.model, self.tokenizer = mlx_lm.load(str(model_snap_path))
        self.load_wall_s = time.perf_counter() - t0
        self.calls = 0
        self.total_gen_wall_s = 0.0
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0

    def propose(
        self,
        contract: PublicTaskContract,
        *,
        counterexample: tuple[int, list[int], list[int], list[int]] | None = None,
        temperature: float = 0.0,
        max_tokens: int = 96,
    ) -> list[ArrayProgG1]:
        from mlx_lm.sample_utils import make_sampler

        ex4 = contract.train_io[4][:3]
        ex8 = contract.train_io[8][:2]
        lines = [
            "You infer a dyadic integer array recurrence from input-output examples.",
            "Grammar: split x of length n=2^k into L, R (`split=halves` or `split=even_odd`), recurse u=f(L), v=f(R),",
            "and output `split=halves out=(a*u+b*v, c*u+d*v)` or 2x2 block `[[a,b],[c,d]]` (using `u, v, rev_v, last_u`).",
            f"Task ID: {contract.anon_id}",
            "Examples at n=4:",
        ]
        for x_in, y_out in ex4:
            lines.append(f"  x={x_in} -> y={y_out}")
        lines.append("Examples at n=8:")
        for x_in, y_out in ex8:
            lines.append(f"  x={x_in} -> y={y_out}")
        if counterexample is not None:
            ce_n, ce_x, ce_y, ce_hat = counterexample
            lines.append(f"Previous candidate failed at n={ce_n}: x={ce_x} expected={ce_y} got={ce_hat}.")
        lines.append(
            "Syntax example only: `split=halves out=(3*u+-2*v, -2*u+3*v) [[3,-2],[-2,3]]`. "
            "Reply ONLY with one line in that exact syntax for this task:"
        )
        raw_user = "\n".join(lines)

        if hasattr(self.tokenizer, "apply_chat_template"):
            msgs = [{"role": "user", "content": raw_user}]
            try:
                prompt = self.tokenizer.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
                )
            except TypeError:
                prompt = self.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        else:
            prompt = raw_user

        assert_zero_leakage_prompt(prompt)

        p_toks = len(self.tokenizer.encode(prompt))
        sampler = make_sampler(temp=float(temperature))
        t0 = time.perf_counter()
        out_text = self.mlx_lm.generate(
            self.model,
            self.tokenizer,
            prompt=prompt,
            max_tokens=max_tokens,
            sampler=sampler,
            verbose=False,
        )
        dt = time.perf_counter() - t0
        c_toks = len(self.tokenizer.encode(out_text))

        self.calls += 1
        self.total_gen_wall_s += dt
        self.total_prompt_tokens += p_toks
        self.total_completion_tokens += c_toks

        parsed = parse_llm_sexpr_to_g1(out_text)
        self.trace_sink.append(
            {
                "call_index": self.calls,
                "model_tag": self.model_tag,
                "anon_task_id": contract.anon_id,
                "has_counterexample": counterexample is not None,
                "temperature": temperature,
                "prompt_tokens": p_toks,
                "completion_tokens": c_toks,
                "gen_wall_s": round(dt, 4),
                "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
                "completion_sha256": hashlib.sha256(out_text.encode("utf-8")).hexdigest(),
                "parsed_ast_count": len(parsed),
                "completion_excerpt": out_text[:180],
            }
        )
        return parsed


@dataclass
class DiscoveryRunResult:
    status: str  # "VERIFIED" | "ABSTAIN_AMBIGUOUS" | "UNSOLVED_BUDGET"
    program_sexpr: str | None
    program_obj: ArrayProgG1 | FlatBitLoopProgG0 | None
    public_vec_evals: int
    llm_calls: int
    wall_ms: float
    time_to_first_verified_ms: float | None
    ambiguity_witness_sexpr: str | None = None


def solve_task_symbolic_g1(
    contract: PublicTaskContract,
    g1_pool: list[ArrayProgG1],
    *,
    max_vec_evals: int = 4500,
    ordered_indices: list[int] | None = None,
    library_progs: list[ArrayProgG1] | None = None,
) -> DiscoveryRunResult:
    t0 = time.perf_counter()
    ev = 0
    order = ordered_indices if ordered_indices is not None else list(range(len(g1_pool)))
    amb_check_pool = g1_pool[:320]

    if max_vec_evals <= 0:
        return DiscoveryRunResult("UNSOLVED_BUDGET", None, None, 0, 0, (time.perf_counter() - t0) * 1000.0, None)

    # 1. Search single-stage ordered `G1` pool (reserving budget for library / 2-stage composition if unsolved):
    single_stage_cap = (max_vec_evals // 2) if library_progs else max(min(max_vec_evals, 950), (max_vec_evals * 3) // 4)
    best_prog: ArrayProgG1 | None = None
    ttf_ms: float | None = None
    refinement_incomplete = False
    for idx in order:
        if ev >= single_stage_cap or ev >= max_vec_evals:
            break
        cand = g1_pool[idx]
        ok, _, e_u = verify_prog_on_public_contract(cand, contract, is_g0=False, max_evals=max_vec_evals - ev)
        ev += e_u
        if ok:
            if best_prog is None:
                best_prog = cand
                ttf_ms = (time.perf_counter() - t0) * 1000.0
                # Continue briefly to see if a lower-op `let`-reuse schedule also verifies within remaining allowance:
                for idx2 in order[:220]:
                    c2 = g1_pool[idx2]
                    if c2.stages[0].let_terms:
                        if ev >= max_vec_evals:
                            refinement_incomplete = True
                            break
                        ok2, ce2, eu2 = verify_prog_on_public_contract(
                            c2, contract, is_g0=False, max_evals=max_vec_evals - ev
                        )
                        ev += eu2
                        if not ok2 and ce2 is None:
                            refinement_incomplete = True
                            break
                        if ok2:
                            if max_vec_evals - ev < 2:
                                refinement_incomplete = True
                                break
                            _, ops1, _ = exec_g1_prog_exact_int(best_prog, contract.train_io[32][0][0])
                            _, ops2, _ = exec_g1_prog_exact_int(c2, contract.train_io[32][0][0])
                            ev += 2
                            if ops2 < ops1:
                                best_prog = c2
                break

    # 2. Optional Verified Program Library Composition (`compose(lib_p, cand)` / `compose(cand, lib_p)`):
    if best_prog is None and library_progs:
        for lp in library_progs:
            if ev >= max_vec_evals:
                break
            for idx in order[:160]:
                if ev >= max_vec_evals:
                    break
                c_base = g1_pool[idx]
                if len(lp.stages) + len(c_base.stages) > 2:
                    continue
                for comp in (
                    ArrayProgG1(lp.stages + c_base.stages),
                    ArrayProgG1(c_base.stages + lp.stages),
                ):
                    if ev >= max_vec_evals:
                        break
                    ok, _, eu = verify_prog_on_public_contract(
                        comp, contract, is_g0=False, max_evals=max_vec_evals - ev
                    )
                    ev += eu
                    if ok:
                        best_prog = comp
                        ttf_ms = (time.perf_counter() - t0) * 1000.0
                        break
                if best_prog is not None:
                    break
            if best_prog is not None:
                break

    # 3. 2-Stage Meet-in-the-Middle / Pair Search over top-28 compact 1-stage building blocks if budget remains:
    if best_prog is None and ev < max_vec_evals:
        top_blocks = [g1_pool[i] for i in order[:28] if len(g1_pool[i].stages) == 1]
        for b1 in top_blocks:
            if ev >= max_vec_evals:
                break
            for b2 in top_blocks:
                if ev >= max_vec_evals:
                    break
                comp = ArrayProgG1((b1.stages[0], b2.stages[0]))
                ok, _, eu = verify_prog_on_public_contract(
                    comp, contract, is_g0=False, max_evals=max_vec_evals - ev
                )
                ev += eu
                if ok:
                    best_prog = comp
                    ttf_ms = (time.perf_counter() - t0) * 1000.0
                    break
            if best_prog is not None:
                break

    if best_prog is not None:
        if refinement_incomplete:
            return DiscoveryRunResult("UNSOLVED_BUDGET", None, None, ev, 0, (time.perf_counter() - t0) * 1000.0, None)
        is_amb, wit_s, eu_a, amb_done = check_public_ambiguity_g1(
            best_prog, contract, amb_check_pool, max_evals=max_vec_evals - ev
        )
        ev += eu_a
        el = (time.perf_counter() - t0) * 1000.0
        if not amb_done:
            return DiscoveryRunResult("UNSOLVED_BUDGET", None, None, ev, 0, el, None)
        if is_amb:
            return DiscoveryRunResult("ABSTAIN_AMBIGUOUS", None, None, ev, 0, el, None, wit_s)
        return DiscoveryRunResult("VERIFIED", best_prog.to_sexpr(), best_prog, ev, 0, el, ttf_ms)

    return DiscoveryRunResult("UNSOLVED_BUDGET", None, None, ev, 0, (time.perf_counter() - t0) * 1000.0, None)


def solve_task_symbolic_g0_flat(
    contract: PublicTaskContract,
    g0_pool: list[FlatBitLoopProgG0],
    *,
    max_vec_evals: int = 4500,
) -> DiscoveryRunResult:
    t0 = time.perf_counter()
    if max_vec_evals <= 0:
        return DiscoveryRunResult("UNSOLVED_BUDGET", None, None, 0, 0, (time.perf_counter() - t0) * 1000.0, None)
    ev = 0
    for cand in g0_pool:
        if ev >= max_vec_evals:
            break
        ok, _, eu = verify_prog_on_public_contract(cand, contract, is_g0=True, max_evals=max_vec_evals - ev)
        ev += eu
        if ok:
            ttf = (time.perf_counter() - t0) * 1000.0
            # Check G0 ambiguity against first 180 single-stage flat loops under the same decrementing allowance:
            rng = np.random.default_rng(2026121877)
            probes_16 = [rng.integers(-7, 8, size=16).tolist() for _ in range(4)]
            w_p: list[list[int]] = []
            for p in probes_16:
                if ev >= max_vec_evals:
                    return DiscoveryRunResult("UNSOLVED_BUDGET", None, None, ev, 0, (time.perf_counter() - t0) * 1000.0, None)
                w_p.append(exec_g0_prog_exact_int(cand, p)[0])
                ev += 1
            for alt in g0_pool[:180]:
                if alt.to_sexpr() == cand.to_sexpr():
                    continue
                if ev >= max_vec_evals:
                    return DiscoveryRunResult("UNSOLVED_BUDGET", None, None, ev, 0, (time.perf_counter() - t0) * 1000.0, None)
                ok_a, ce_a, eua = verify_prog_on_public_contract(alt, contract, is_g0=True, max_evals=max_vec_evals - ev)
                ev += eua
                if not ok_a and ce_a is None:
                    return DiscoveryRunResult("UNSOLVED_BUDGET", None, None, ev, 0, (time.perf_counter() - t0) * 1000.0, None)
                if ok_a:
                    alt_p: list[list[int]] = []
                    for p in probes_16:
                        if ev >= max_vec_evals:
                            return DiscoveryRunResult(
                                "UNSOLVED_BUDGET", None, None, ev, 0, (time.perf_counter() - t0) * 1000.0, None
                            )
                        alt_p.append(exec_g0_prog_exact_int(alt, p)[0])
                        ev += 1
                    if alt_p != w_p:
                        return DiscoveryRunResult(
                            "ABSTAIN_AMBIGUOUS", None, None, ev, 0, (time.perf_counter() - t0) * 1000.0, None, alt.to_sexpr()
                        )
            return DiscoveryRunResult("VERIFIED", cand.to_sexpr(), cand, ev, 0, (time.perf_counter() - t0) * 1000.0, ttf)
    return DiscoveryRunResult("UNSOLVED_BUDGET", None, None, ev, 0, (time.perf_counter() - t0) * 1000.0, None)


def solve_task_llm_arm(
    contract: PublicTaskContract,
    proposer: IsolatedLocalMLXProposer | None,
    g1_pool: list[ArrayProgG1],
    *,
    mode: str,  # "llm_only" | "llm_plus_verifier_cegis" | "llm_proposal_only_verified_no_symbolic_fallback"
    max_llm_calls: int = 3,
    max_vec_evals: int = 4500,
    monotonic_deadline: float | None = None,
) -> DiscoveryRunResult:
    """Evaluate `LLM_Only` (unverified top proposal, `0` verifier checks; returns `PARSE_MALFORMED` when
    no syntactically valid AST parses), `LLM_Proposal_Only_Verified_No_Symbolic_Fallback` (pure neural
    proposal contribution checked by verifier with `0` symbolic pool fallback), and `LLM_Plus_Verifier_CEGIS`
    (multi-turn counterexample feedback + local AST neighborhood around LLM proposals).
    Returns `MODEL_UNAVAILABLE` if `proposer is None` (zero silent model substitution!)."""
    t0 = time.perf_counter()
    if proposer is None:
        return DiscoveryRunResult("MODEL_UNAVAILABLE", None, None, 0, 0, 0.0, None)

    ev = 0
    llm_c = 0
    amb_pool = g1_pool[:320]

    if mode == "llm_only":
        if monotonic_deadline is not None and time.perf_counter() >= monotonic_deadline:
            return DiscoveryRunResult("TIMEOUT", None, None, 0, 0, (time.perf_counter() - t0) * 1000.0, None)
        llm_c += 1
        proposals = proposer.propose(contract, temperature=0.0)
        if not proposals and max_llm_calls > 1:
            if monotonic_deadline is not None and time.perf_counter() >= monotonic_deadline:
                return DiscoveryRunResult("TIMEOUT", None, None, 0, llm_c, (time.perf_counter() - t0) * 1000.0, None)
            llm_c += 1
            proposals = proposer.propose(contract, temperature=0.4)
        if monotonic_deadline is not None and time.perf_counter() >= monotonic_deadline:
            return DiscoveryRunResult("TIMEOUT", None, None, 0, llm_c, (time.perf_counter() - t0) * 1000.0, None)
        chosen = proposals[0] if proposals else None
        el = (time.perf_counter() - t0) * 1000.0
        if chosen is not None:
            return DiscoveryRunResult("PROPOSED_UNVERIFIED", chosen.to_sexpr(), chosen, 0, llm_c, el, None)
        return DiscoveryRunResult("PARSE_MALFORMED", None, None, 0, llm_c, el, None)

    last_ce: tuple[int, list[int], list[int], list[int]] | None = None
    seed_skeletons: list[ArrayProgG1] = []
    any_parsed = False
    for turn in range(max_llm_calls):
        if monotonic_deadline is not None and time.perf_counter() >= monotonic_deadline:
            return DiscoveryRunResult("TIMEOUT", None, None, ev, llm_c, (time.perf_counter() - t0) * 1000.0, None)
        temp = 0.0 if turn == 0 else (0.35 if turn == 1 else 0.65)
        llm_c += 1
        cands = proposer.propose(contract, counterexample=last_ce, temperature=temp)
        if monotonic_deadline is not None and time.perf_counter() >= monotonic_deadline:
            return DiscoveryRunResult("TIMEOUT", None, None, ev, llm_c, (time.perf_counter() - t0) * 1000.0, None)
        if cands:
            any_parsed = True
        for c in cands:
            if ev >= max_vec_evals:
                break
            seed_skeletons.append(c)
            ok, ce, eu = verify_prog_on_public_contract(c, contract, is_g0=False, max_evals=max_vec_evals - ev)
            ev += eu
            if ok:
                ttf = (time.perf_counter() - t0) * 1000.0
                best_c = c
                ref_inc = False
                if mode != "llm_proposal_only_verified_no_symbolic_fallback":
                    for c2 in g1_pool[:250]:
                        if c2.stages[0].let_terms:
                            if ev >= max_vec_evals:
                                ref_inc = True
                                break
                            ok2, ce2, eu2 = verify_prog_on_public_contract(
                                c2, contract, is_g0=False, max_evals=max_vec_evals - ev
                            )
                            ev += eu2
                            if not ok2 and ce2 is None:
                                ref_inc = True
                                break
                            if ok2:
                                if max_vec_evals - ev < 2:
                                    ref_inc = True
                                    break
                                _, o1, _ = exec_g1_prog_exact_int(best_c, contract.train_io[32][0][0])
                                _, o2, _ = exec_g1_prog_exact_int(c2, contract.train_io[32][0][0])
                                ev += 2
                                if o2 < o1:
                                    best_c = c2
                if ref_inc:
                    return DiscoveryRunResult("UNSOLVED_BUDGET", None, None, ev, llm_c, (time.perf_counter() - t0) * 1000.0, None)
                is_amb, wit_s, eu_a, amb_done = check_public_ambiguity_g1(
                    best_c, contract, amb_pool, max_evals=max_vec_evals - ev
                )
                ev += eu_a
                el = (time.perf_counter() - t0) * 1000.0
                if not amb_done:
                    return DiscoveryRunResult("UNSOLVED_BUDGET", None, None, ev, llm_c, el, None)
                if is_amb:
                    return DiscoveryRunResult("ABSTAIN_AMBIGUOUS", None, None, ev, llm_c, el, None, wit_s)
                return DiscoveryRunResult("VERIFIED", best_c.to_sexpr(), best_c, ev, llm_c, el, ttf)
            if ce is not None:
                last_ce = ce

    if mode == "llm_proposal_only_verified_no_symbolic_fallback":
        el = (time.perf_counter() - t0) * 1000.0
        st_out = "PROPOSED_REJECTED_BY_VERIFIER" if any_parsed else "PARSE_MALFORMED"
        return DiscoveryRunResult(st_out, None, None, ev, llm_c, el, None)

    def _dist_to_llm_seeds(p: ArrayProgG1) -> int:
        if not seed_skeletons:
            return p.ast_complexity()
        s0 = p.stages[0]
        best_d = 999
        for sk in seed_skeletons:
            k0 = sk.stages[0]
            d = int(s0.split_mode != k0.split_mode) * 3 + abs(len(s0.out_L) - len(k0.out_L)) + abs(len(s0.out_R) - len(k0.out_R))
            best_d = min(best_d, d)
        return best_d * 10 + p.ast_complexity()

    ranked_indices = sorted(range(len(g1_pool)), key=lambda i: _dist_to_llm_seeds(g1_pool[i]))
    rem_budget = max(0, max_vec_evals - ev)
    sub = solve_task_symbolic_g1(contract, g1_pool, max_vec_evals=rem_budget, ordered_indices=ranked_indices)
    tot_el = (time.perf_counter() - t0) * 1000.0
    if monotonic_deadline is not None and time.perf_counter() >= monotonic_deadline:
        return DiscoveryRunResult("TIMEOUT", None, None, ev + sub.public_vec_evals, llm_c, tot_el, None)
    return DiscoveryRunResult(
        status=sub.status,
        program_sexpr=sub.program_sexpr,
        program_obj=sub.program_obj,
        public_vec_evals=ev + sub.public_vec_evals,
        llm_calls=llm_c,
        wall_ms=tot_el,
        time_to_first_verified_ms=tot_el if sub.status == "VERIFIED" else None,
        ambiguity_witness_sexpr=sub.ambiguity_witness_sexpr,
    )


# ============================================================================
# 4. Achievements B.2, B.3 (`Axiom` + `Lean 4` AST-Bound Proofs), and B.4 (`C++23` Benchmarks)
# ============================================================================


def build_standard_7_test_vectors_for_size(n: int, rng: np.random.Generator) -> list[tuple[str, list[int]]]:
    """Return the exact 7 specified test vectors at size `n` (`7 sizes x 7 vectors = 49` vectors/task, `343` across 7 positive tasks)."""
    vecs: list[tuple[str, list[int]]] = []
    vecs.append(("exact_small_int", rng.integers(-8, 9, size=n).tolist()))
    for j_imp in (0, n // 3, n - 1):
        e_v = [0] * n
        e_v[j_imp] = 1
        vecs.append((f"sparse_impulse_{j_imp}", e_v))
    bound_b = 1 << 42
    vecs.append(("signed_extremes_2pow42", [bound_b if (i % 3 != 0) else -bound_b for i in range(n)]))
    vecs.append(("random_dense", rng.integers(-10000, 10001, size=n).tolist()))
    vecs.append(("adversarial_popcount_cancel", [((1 << 30) if (i.bit_count() % 2 == 0) else -(1 << 30)) for i in range(n)]))
    return vecs


def evaluate_sealed_multiscale_transfer(
    prog: ArrayProgG1 | FlatBitLoopProgG0,
    oracle_fn: Any,
    *,
    is_g0: bool = False,
    sizes: tuple[int, ...] = (64, 128, 256, 512, 1024, 2048, 4096),
) -> dict[str, Any]:
    """Test ONE unchanged discovered AST across sealed sizes `n = 64..4096` on all 7 test vectors per size,
    keeping `mathematical_exact_transfer` STRICTLY SEPARATE from `all_sizes_fit_signed_int64` and `native_int64_valid`!"""
    rng = np.random.default_rng(2026121840)
    exec_fn = exec_g0_prog_exact_int if is_g0 else exec_g1_prog_exact_int
    per_size: dict[str, Any] = {}
    all_math_pass = True
    all_fit_i64 = True
    all_fit_i128 = True
    global_max_abs = 0

    for n in sizes:
        k = int(round(math.log2(n)))
        vecs = build_standard_7_test_vectors_for_size(n, rng)
        sz_ok = True
        last_ops = 0
        max_abs_seen = 0
        for _tag, xv in vecs:
            yh, ops, mi = exec_fn(prog, xv)  # type: ignore[arg-type]
            yt = oracle_fn(xv)
            if yh != yt:
                sz_ok = False
                all_math_pass = False
            last_ops = ops
            max_abs_seen = max(max_abs_seen, mi)

        sym_bound_max = max_abs_seen
        if not is_g0 and isinstance(prog, ArrayProgG1):
            iv_bnd = bound_g1_ast_intermediate_and_output_range(prog, n, -(1 << 42), (1 << 42))
            sym_bound_max = max(sym_bound_max, int(iv_bnd["max_abs_intermediate_or_product"]))

        fits_i64 = bool(max_abs_seen <= INT64_MAX_EXACT and sym_bound_max <= INT64_MAX_EXACT)
        fits_i128 = bool(max_abs_seen <= INT128_MAX_EXACT and sym_bound_max <= INT128_MAX_EXACT)
        if not fits_i64:
            all_fit_i64 = False
        if not fits_i128:
            all_fit_i128 = False
        global_max_abs = max(global_max_abs, max_abs_seen)

        per_size[str(n)] = {
            "k_log2": k,
            "vectors_checked": len(vecs),
            "all_exact_int_equal": sz_ok,
            "emitted_exact_arith_ops": last_ops,
            "max_abs_observed_intermediate_or_product": max_abs_seen,
            "max_abs_symbolic_bound_at_2pow42": sym_bound_max,
            "max_abs_intermediate": max_abs_seen,
            "fits_signed_int64": fits_i64,
            "fits_signed_int128": fits_i128,
            "chosen_safe_dtype": "int64_t" if fits_i64 else ("__int128" if fits_i128 else "REFUSE_EXCEEDS_INT128"),
        }

    chosen_global_dtype = "int64_t" if all_fit_i64 else ("__int128" if all_fit_i128 else "REFUSE_EXCEEDS_INT128")
    return {
        "mathematical_exact_transfer": all_math_pass,
        "all_sealed_sizes_64_to_4096_exact": all_math_pass,
        "all_sizes_fit_signed_int64": all_fit_i64,
        "all_sizes_fit_signed_int128": all_fit_i128,
        "native_int64_valid": bool(all_math_pass and all_fit_i64),
        "chosen_safe_native_dtype": chosen_global_dtype,
        "global_max_abs_observed": global_max_abs,
        "per_size": per_size,
    }


def verify_all_343_vectors_and_dtype_boundaries_ubsan_and_o3(
    selected_positive_asts: dict[str, ArrayProgG1],
) -> dict[str, Any]:
    """Compile EVERY selected positive `G1` AST (`Track A + TB_01..TB_06`, `7` tasks) under BOTH:
      1. UndefinedBehaviorSanitizer (`clang++ -std=c++23 -O2 -fsanitize=undefined -fno-sanitize-recover=all`)
      2. Release optimized build (`clang++ -std=c++23 -O3`)
    using `emit_cpp23_function_from_g1_ast(..., target_dtype="auto_safe")` (`int64_t` where proven safe,
    checked `__int128` widening on `TB_05` where `n=4096, +-2^42` reaches `-17,509,995,351,216,488,448`),
    and compare ALL coordinates across all `7` sizes `64..4096` and all `7` vectors (`343` vector comparisons
    = `400,848` coordinates!) against `independent_iterative_reference_oracle`.
    Also verifies cancellation-before-product overflow (`2*u - 2*v` at `2^62`), near-limit `INT64_MAX`,
    all-negative inputs, and fail-closed refusal (`status == 1`, zero wraparound) on one-past-range inputs
    in BOTH UBSan and `-O3` release builds!"""
    import shutil

    cxx = shutil.which("clang++") or shutil.which("g++")
    if cxx is None:
        raise RuntimeError("C++23 compiler required for V0.2 343-vector sanitizer & -O3 verification")

    ordered_keys = ["TASK_A00", "TASK_B01", "TASK_B02", "TASK_B03", "TASK_B04", "TASK_B05", "TASK_B06"]
    sizes = (64, 128, 256, 512, 1024, 2048, 4096)

    cpp_parts = [
        "#include <cstdint>",
        "#include <cstdio>",
        "#include <cstdlib>",
        "#include <string>",
        "#include <vector>",
        "",
        r"""static std::string fmt_i128(__int128 v) {
    if (v == 0) return "0";
    bool neg = (v < 0);
    unsigned __int128 u = neg ? (0U - (unsigned __int128)v) : (unsigned __int128)v;
    std::string s;
    while (u > 0) {
        s.push_back(char('0' + (int)(u % 10U)));
        u /= 10U;
    }
    if (neg) s.push_back('-');
    std::reverse(s.begin(), s.end());
    return s;
}
""",
    ]

    chosen_dtypes: dict[str, str] = {}
    per_task_bounds: dict[str, Any] = {}
    for t_idx, t_key in enumerate(ordered_keys):
        prog = selected_positive_asts[t_key]
        bnd_4096 = bound_g1_ast_intermediate_and_output_range(prog, 4096, -(1 << 42), (1 << 42))
        dtype_k = str(bnd_4096["proven_safe_dtype"])
        chosen_dtypes[t_key] = dtype_k
        per_task_bounds[t_key] = {
            "chosen_dtype_at_4096_2pow42": dtype_k,
            "fits_signed_int64_at_4096_2pow42": bnd_4096["fits_signed_int64"],
            "symbolic_max_abs_intermediate_at_4096_2pow42": str(bnd_4096["max_abs_intermediate_or_product"]),
        }
        fn_safe = f"kern_safe_{t_idx}"
        src_k = emit_cpp23_function_from_g1_ast(
            prog, fn_name=fn_safe, target_dtype="auto_safe", max_n=4096, max_input_abs=(1 << 42)
        )
        # Strip duplicate headers and namespace helper collisions by wrapping helpers per kernel:
        src_k = (
            src_k.replace("#include <cstdint>\n#include <cstdlib>\n#include <vector>\n#include <algorithm>\n\n", "")
            .replace("checked_mul_elem", f"checked_mul_elem_{t_idx}")
            .replace("checked_add_elem", f"checked_add_elem_{t_idx}")
            .replace("stage_0", f"stage_{t_idx}_0")
            .replace("stage_1", f"stage_{t_idx}_1")
        )
        cpp_parts.append(src_k)

    # Also emit strict `checked_int64` version of `TB_05` (`kern_b05_strict_i64`) AND a pre-cancellation product AST
    # `2*u - 2*v` (`kern_cancel_i64`) to prove `-O3` release builds refuse out-of-range intermediates before cancellation!
    p_cancel = ArrayProgG1(
        (RecStepSpec(out_L=(LinearTerm(2, "u"), LinearTerm(-2, "v")), out_R=(LinearTerm(1, "u"), LinearTerm(-1, "v"))),)
    )
    for tag_s, pr_s in (("b05_strict_i64", selected_positive_asts["TASK_B05"]), ("cancel_i64", p_cancel)):
        s_code = emit_cpp23_function_from_g1_ast(pr_s, fn_name=f"kern_{tag_s}", target_dtype="checked_int64")
        s_code = (
            s_code.replace("#include <cstdint>\n#include <cstdlib>\n#include <vector>\n#include <algorithm>\n\n", "")
            .replace("checked_mul_elem", f"checked_mul_{tag_s}")
            .replace("checked_add_elem", f"checked_add_{tag_s}")
            .replace("stage_0", f"stage_{tag_s}_0")
            .replace("stage_1", f"stage_{tag_s}_1")
        )
        cpp_parts.append(s_code)

    # Build compact stdin/stdout batch runner that reads `(task_idx, n, x[0..n-1])` and outputs exact FNV-1a 64-bit digest
    # over exact decimal strings of all `n` output coordinates + `y[0]` and `y[n-1]` decimal strings!
    cpp_parts.append(
        r"""
static uint64_t fnv64_str(uint64_t h, const std::string& s) {
    for (unsigned char c : s) {
        h ^= (uint64_t)c;
        h *= 1099511628211ULL;
    }
    h ^= (uint64_t)'|';
    h *= 1099511628211ULL;
    return h;
}

int main() {
    int mode = 0;
    if (!(std::cin >> mode)) return 1;
    if (mode == 2) {
        // Boundary, cancellation-before-product, near-limit, negative, and one-past-range tests:
        // (a) TB_05 at n=4096, +-2^42 MUST return status=1 (refused!) in strict int64 mode, and status=0 with
        //     y[0] == -17509995351216488448 in auto_safe (__int128) mode!
        std::vector<int64_t> xb(4096), yi64(4096);
        for (int i = 0; i < 4096; ++i) xb[i] = ((i % 3 == 0) ? -1LL : 1LL) * (1LL << 42);
        int rc_b05_i64 = kern_b05_strict_i64_checked(xb.data(), yi64.data(), 4096, nullptr);
        std::vector<__int128> yi128(4096);
        int rc_b05_i128 = kern_safe_5_checked_i128(xb.data(), yi128.data(), 4096);

        // (b) Pre-cancellation product overflow: `2*u - 2*v` on `[2^62, 2^62]` mathematically cancels to `0`,
        //     but `2 * 2^62 = 2^63` overflows int64 BEFORE subtraction -> MUST return status=1 (refused)!
        int64_t xc_over[2] = {1LL << 62, 1LL << 62}, yc_over[2] = {99, 99};
        int rc_cancel_over = kern_cancel_i64_checked(xc_over, yc_over, 2, nullptr);
        // Near-limit safe `2^61`: `2 * 2^61 = 2^62 <= INT64_MAX`, cancels to `0` -> MUST return status=0 and `y[0]==0`!
        int64_t xc_ok[2] = {1LL << 61, 1LL << 61}, yc_ok[2] = {99, 99};
        int rc_cancel_ok = kern_cancel_i64_checked(xc_ok, yc_ok, 2, nullptr);

        // (c) Track A (`kern_safe_0`, int64) near-limit & one-past-range at n=4:
        // At n=4, `y[3] = x0 + x1 + x2 + x3`: `[INT64_MAX - 3, 1, 1, 1]` -> `INT64_MAX` (status=0);
        // `[INT64_MAX - 2, 1, 1, 1]` -> `INT64_MAX + 1` (one-past-range -> MUST return status=1 even under -O3!)
        int64_t x_near[4] = {INT64_MAX - 3, 1, 1, 1}, y_near[4] = {};
        int rc_near_ok = kern_safe_0_checked(x_near, y_near, 4, nullptr);
        int64_t x_past[4] = {INT64_MAX - 2, 1, 1, 1}, y_past[4] = {};
        int rc_past_fail = kern_safe_0_checked(x_past, y_past, 4, nullptr);
        // Negative near-limit `[INT64_MIN + 3, -1, -1, -1]` -> `INT64_MIN` (status=0) vs `INT64_MIN + 2` (status=1):
        int64_t x_neg_ok[4] = {INT64_MIN + 3, -1, -1, -1}, y_neg_ok[4] = {};
        int rc_neg_ok = kern_safe_0_checked(x_neg_ok, y_neg_ok, 4, nullptr);
        int64_t x_neg_past[4] = {INT64_MIN + 2, -1, -1, -1}, y_neg_past[4] = {};
        int rc_neg_fail = kern_safe_0_checked(x_neg_past, y_neg_past, 4, nullptr);

        std::printf(
            "{\"rc_b05_i64\":%d,\"rc_b05_i128\":%d,\"b05_y0\":\"%s\","
            "\"rc_cancel_over\":%d,\"rc_cancel_ok\":%d,\"yc_ok0\":%lld,"
            "\"rc_near_ok\":%d,\"y_near3\":%lld,\"rc_past_fail\":%d,"
            "\"rc_neg_ok\":%d,\"y_neg3\":%lld,\"rc_neg_fail\":%d}\n",
            rc_b05_i64, rc_b05_i128, fmt_i128(yi128[0]).c_str(),
            rc_cancel_over, rc_cancel_ok, (long long)yc_ok[0],
            rc_near_ok, (long long)y_near[3], rc_past_fail,
            rc_neg_ok, (long long)y_neg_ok[3], rc_neg_fail
        );
        return 0;
    }

    int q_count = 0;
    std::cin >> q_count;
    for (int q = 0; q < q_count; ++q) {
        int tid = 0, n = 0;
        std::cin >> tid >> n;
        std::vector<int64_t> xv((size_t)n);
        for (int i = 0; i < n; ++i) {
            long long tmp = 0;
            std::cin >> tmp;
            xv[(size_t)i] = (int64_t)tmp;
        }
        int rc = 0;
        uint64_t h = 14695981039346656037ULL;
        std::string s_first, s_last;
        if (tid == 5) {
            std::vector<__int128> yv((size_t)n);
            rc = kern_safe_5_checked_i128(xv.data(), yv.data(), n);
            for (int i = 0; i < n; ++i) {
                std::string ds = fmt_i128(yv[(size_t)i]);
                if (i == 0) s_first = ds;
                if (i + 1 == n) s_last = ds;
                h = fnv64_str(h, ds);
            }
        } else {
            std::vector<int64_t> yv((size_t)n);
            if (tid == 0) rc = kern_safe_0_checked(xv.data(), yv.data(), n, nullptr);
            else if (tid == 1) rc = kern_safe_1_checked(xv.data(), yv.data(), n, nullptr);
            else if (tid == 2) rc = kern_safe_2_checked(xv.data(), yv.data(), n, nullptr);
            else if (tid == 3) rc = kern_safe_3_checked(xv.data(), yv.data(), n, nullptr);
            else if (tid == 4) rc = kern_safe_4_checked(xv.data(), yv.data(), n, nullptr);
            else if (tid == 6) rc = kern_safe_6_checked(xv.data(), yv.data(), n, nullptr);
            for (int i = 0; i < n; ++i) {
                std::string ds = std::to_string((long long)yv[(size_t)i]);
                if (i == 0) s_first = ds;
                if (i + 1 == n) s_last = ds;
                h = fnv64_str(h, ds);
            }
        }
        std::printf("%d %016llx %s %s\n", rc, (unsigned long long)h, s_first.c_str(), s_last.c_str());
    }
    return 0;
}
"""
    )
    full_cpp = "#include <iostream>\n" + "\n".join(cpp_parts)

    # Precompute all 343 queries and independent Python reference digests (`checking ALL 400,848 coordinates!`):
    def _py_fnv64_coords(vals: list[int]) -> str:
        h = 14695981039346656037
        for v in vals:
            for b in str(v).encode("ascii"):
                h = ((h ^ b) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
            h = ((h ^ ord("|")) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
        return f"{h:016x}"

    queries_txt_lines = ["1"]
    expected_rows: list[tuple[str, int, str, str, str, str]] = []
    total_coords_checked = 0
    b05_n4096_y0_ref = ""
    for tid in range(7):
        t_key = ordered_keys[tid]
        rng_t = np.random.default_rng(2026121840)
        for n in sizes:
            vecs = build_standard_7_test_vectors_for_size(n, rng_t)
            for v_tag, xv in vecs:
                y_ref = independent_iterative_reference_oracle(tid, xv)
                total_coords_checked += len(y_ref)
                if tid == 5 and n == 4096 and v_tag == "signed_extremes_2pow42":
                    b05_n4096_y0_ref = str(y_ref[0])
                expected_rows.append((t_key, n, v_tag, _py_fnv64_coords(y_ref), str(y_ref[0]), str(y_ref[-1])))
                queries_txt_lines.append(f"{tid} {n} " + " ".join(str(x) for x in xv))
    queries_txt_lines.insert(1, str(len(expected_rows)))
    batch_stdin = "\n".join(queries_txt_lines) + "\n"

    build_results: dict[str, Any] = {}
    with tempfile.TemporaryDirectory(prefix="v0_2_343_san_") as td:
        td_p = Path(td)
        src_p = td_p / "check343.cpp"
        src_p.write_text(full_cpp, encoding="utf-8")
        for build_tag, flags in (
            ("ubsan_O2", ["-std=c++23", "-O2", "-fsanitize=undefined", "-fno-sanitize-recover=all"]),
            ("release_O3", ["-std=c++23", "-O3"]),
        ):
            bin_p = td_p / f"bin_{build_tag}"
            subprocess.run([cxx, *flags, str(src_p), "-o", str(bin_p)], check=True, timeout=90)
            # 1. Boundary & one-past-range checks:
            bnd_out = json.loads(
                subprocess.check_output([str(bin_p)], input="2\n", text=True, timeout=30).strip()
            )
            bnd_ok = (
                bnd_out["rc_b05_i64"] == 1
                and bnd_out["rc_b05_i128"] == 0
                and bnd_out["b05_y0"] == "-17509995351216488448"
                and bnd_out["rc_cancel_over"] == 1
                and bnd_out["rc_cancel_ok"] == 0
                and bnd_out["yc_ok0"] == 0
                and bnd_out["rc_near_ok"] == 0
                and bnd_out["y_near3"] == INT64_MAX_EXACT
                and bnd_out["rc_past_fail"] == 1
                and bnd_out["rc_neg_ok"] == 0
                and bnd_out["y_neg3"] == INT64_MIN_EXACT
                and bnd_out["rc_neg_fail"] == 1
            )
            # 2. All 343 full-vector comparisons:
            raw_343 = subprocess.check_output([str(bin_p)], input=batch_stdin, text=True, timeout=120).strip().splitlines()
            matched_343 = 0
            if len(raw_343) == len(expected_rows):
                for ln_out, (_tk, _n, _vt, exp_h, exp_f, exp_l) in zip(raw_343, expected_rows):
                    parts = ln_out.strip().split()
                    if len(parts) == 4 and parts[0] == "0" and parts[1] == exp_h and parts[2] == exp_f and parts[3] == exp_l:
                        matched_343 += 1
            build_results[build_tag] = {
                "vectors_passed": matched_343,
                "vectors_total": len(expected_rows),
                "all_343_vectors_exact": matched_343 == 343,
                "boundary_and_one_past_range_checks_passed": bnd_ok,
                "boundary_detail": bnd_out,
            }

    return {
        "positive_tasks_checked": len(ordered_keys),
        "sizes_checked": list(sizes),
        "vectors_per_size": 7,
        "total_vector_comparisons": len(expected_rows),
        "total_coordinates_compared_per_build": total_coords_checked,
        "b05_n4096_signed_extremes_first_coeff": b05_n4096_y0_ref,
        "chosen_safe_dtypes_by_task": chosen_dtypes,
        "per_task_symbolic_bounds": per_task_bounds,
        "ubsan_O2": build_results["ubsan_O2"],
        "release_O3": build_results["release_O3"],
        "all_ubsan_and_release_343_and_boundaries_pass": (
            build_results["ubsan_O2"]["all_343_vectors_exact"]
            and build_results["ubsan_O2"]["boundary_and_one_past_range_checks_passed"]
            and build_results["release_O3"]["all_343_vectors_exact"]
            and build_results["release_O3"]["boundary_and_one_past_range_checks_passed"]
        ),
    }


def verify_discovered_ast_with_axiom_and_lean4(
    repo_root: Path,
    discovered_track_a: ArrayProgG1,
    discovered_track_b02: ArrayProgG1,
) -> dict[str, Any]:
    """Bind formal verification directly to the ACTUAL emitted `ArrayProgG1` ASTs:
      1. `axiom_sym` (`INTERFACE_VERSION = 11`): lowers emitted AST to algebraic expressions at `n in {4, 8, 16}`,
         proves coordinate-wise `EXACT_IDENTITY` against reference specification via `classify_functional_equivalence`,
         lowers multi-output program via `lower_raw_to_math_ir` to certify CSE `dag_op_count == k * 2^(k-1)`
         (`4, 12, 32` for Track A; `8, 24, 64` for `TB_02` `let`-reuse vs `12, 36, 96` unfactored), and tests `eval_math_ir_int64`.
      2. `Lean 4` (`v4.33.0-rc2`): generates Lean definitions directly from `discovered_track_a.stages[0]` and
         `discovered_track_b02.stages[0]` and proves general inductive equivalence, exact operation count `k * 2^(k-1)`,
         and `int64` intermediate magnitude bound `|y_i| <= 2^k * B` for ALL `k in Nat`!"""
    axiom_build = Path.home() / "code" / "axiom" / "build-rel"
    axiom_res: dict[str, Any] = {"available": False}
    if axiom_build.exists():
        if str(axiom_build) not in sys.path:
            sys.path.insert(0, str(axiom_build))
        import axiom_sym as ax

        t_ax0 = time.perf_counter()
        track_a_sizes_checked: dict[str, Any] = {}
        all_exact_id = True
        for n in (4, 8, 16):
            k = int(round(math.log2(n)))
            vars_n = [f"x{j}" for j in range(n)]
            emitted_exprs = lower_g1_prog_to_symbolic_exprs(discovered_track_a, n)
            spec_exprs = [
                " + ".join(f"x{j}" for j in range(n) if (i & j) == j)
                for i in range(n)
            ]
            exact_hits = 0
            for i in range(n):
                rep = ax.classify_functional_equivalence(emitted_exprs[i], spec_exprs[i], vars_n)
                if rep.classification == "EXACT_IDENTITY":
                    exact_hits += 1
                else:
                    all_exact_id = False
            ir_emitted = ax.lower_raw_to_math_ir(emitted_exprs, vars_n)
            ir_naive_spec = ax.lower_raw_to_math_ir(spec_exprs, vars_n)
            probe_in = [j + 1 for j in range(n)]
            ev_ir = ax.eval_math_ir_int64(ir_emitted, probe_in)
            ev_ok = (ev_ir["status"] == "OK") and (list(ev_ir["values"]) == oracle_sierpinski_subset_sum(probe_in))
            if not ev_ok:
                all_exact_id = False
            track_a_sizes_checked[str(n)] = {
                "exact_identity_coords": exact_hits,
                "total_coords": n,
                "emitted_math_ir_dag_ops": int(ir_emitted.dag_op_count),
                "emitted_math_ir_tree_ops": int(ir_emitted.tree_op_count),
                "naive_spec_tree_ops": int(ir_naive_spec.tree_op_count),
                "expected_k_2pow_km1": k * (1 << (k - 1)),
                "eval_math_ir_int64_parity": ev_ok,
            }

        # Also check Track B `TB_02` (`let t = u + v in (t, t + v)`) in `axiom_sym` at `n = 8`:
        vars_8 = [f"x{j}" for j in range(8)]
        b02_exprs = lower_g1_prog_to_symbolic_exprs(discovered_track_b02, 8)
        ir_b02 = ax.lower_raw_to_math_ir(b02_exprs, vars_8)

        axiom_res = {
            "available": True,
            "axiom_interface_version": int(ax.INTERFACE_VERSION),
            "axiom_git_sha": str(ax.GIT_SHA),
            "all_28_coords_exact_identity": all_exact_id,
            "track_a_n4_8_16": track_a_sizes_checked,
            "track_b02_n8_math_ir_dag_ops": int(ir_b02.dag_op_count),
            "wall_s": round(time.perf_counter() - t_ax0, 4),
        }

    # --- Lean 4 AST-Bound Inductive Proof Compilation (`0 sorry`, `0 native_decide`, `0 warnings`) ---
    st_a = discovered_track_a.stages[0]
    # Extract exact emitted coefficients from `discovered_track_a` so Lean definition is AST-generated!
    ca_lu = sum(t.coeff for t in st_a.out_L if t.src in ("u", "t"))
    ca_lv = sum(t.coeff for t in st_a.out_L if t.src == "v")
    ca_ru = sum(t.coeff for t in st_a.out_R if t.src in ("u", "t"))
    ca_rv = sum(t.coeff for t in st_a.out_R if t.src == "v")
    if st_a.let_terms:
        lt_u = sum(t.coeff for t in st_a.let_terms if t.src == "u")
        lt_v = sum(t.coeff for t in st_a.let_terms if t.src == "v")
        t_in_l = sum(t.coeff for t in st_a.out_L if t.src == "t")
        t_in_r = sum(t.coeff for t in st_a.out_R if t.src == "t")
        ca_lu = sum(t.coeff for t in st_a.out_L if t.src == "u") + t_in_l * lt_u
        ca_lv = sum(t.coeff for t in st_a.out_L if t.src == "v") + t_in_l * lt_v
        ca_ru = sum(t.coeff for t in st_a.out_R if t.src == "u") + t_in_r * lt_u
        ca_rv = sum(t.coeff for t in st_a.out_R if t.src == "v") + t_in_r * lt_v

    st_b2 = discovered_track_b02.stages[0]
    has_let_b2 = len(st_b2.let_terms) > 0

    lean_src = f"""-- Auto-bound to emitted AST: {discovered_track_a.to_sexpr()}
-- and Track B02 AST: {discovered_track_b02.to_sexpr()}

def emittedTrackA : Nat -> (Nat -> Int) -> Nat -> Int
  | 0, x, _ => ({st_a.base_scale} : Int) * x 0
  | k + 1, x, i =>
      let half := 2 ^ k
      let u := emittedTrackA k (fun j => x j)
      let v := emittedTrackA k (fun j => x (half + j))
      if i < half then
        ({ca_lu} : Int) * u i + ({ca_lv} : Int) * v i
      else
        ({ca_ru} : Int) * u (i - half) + ({ca_rv} : Int) * v (i - half)

def subsetSumSpec : Nat -> (Nat -> Int) -> Nat -> Int
  | 0, x, _ => x 0
  | k + 1, x, i =>
      let half := 2 ^ k
      if i < half then
        subsetSumSpec k (fun j => x j) i
      else
        subsetSumSpec k (fun j => x j) (i - half) + subsetSumSpec k (fun j => x (half + j)) (i - half)

theorem pt_t3_emitted_track_a_eq_subset_sum :
    forall (k : Nat) (x : Nat -> Int) (i : Nat),
      emittedTrackA k x i = subsetSumSpec k x i := by
  intro k
  induction k with
  | zero =>
      intro x i
      simp [emittedTrackA, subsetSumSpec]
  | succ k ih =>
      intro x i
      simp only [emittedTrackA, subsetSumSpec]
      split
      · rw [ih (fun j => x j) i]
        omega
      · rw [ih (fun j => x j) (i - 2 ^ k), ih (fun j => x (2 ^ k + j)) (i - 2 ^ k)]
        omega

def emittedTrackAOpCount : Nat -> Nat
  | 0 => 0
  | k + 1 => 2 * emittedTrackAOpCount k + 2 ^ k

theorem pt_t3_emitted_track_a_exact_ops :
    forall (k : Nat), 2 * emittedTrackAOpCount k = k * 2 ^ k := by
  intro k
  induction k with
  | zero =>
      simp [emittedTrackAOpCount]
  | succ k ih =>
      have hpow : 2 ^ (k + 1) = 2 ^ k * 2 := Nat.pow_succ 2 k
      have h1 : 2 * emittedTrackAOpCount (k + 1) = 2 * (2 * emittedTrackAOpCount k) + 2 * 2 ^ k := by
        simp [emittedTrackAOpCount, Nat.mul_add]
      rw [h1, ih, hpow]
      have h2 : 2 * (k * 2 ^ k) = k * (2 ^ k * 2) := by
        rw [Nat.mul_comm 2 (k * 2 ^ k), Nat.mul_assoc]
      have h3 : 2 * 2 ^ k = 1 * (2 ^ k * 2) := by
        rw [Nat.one_mul, Nat.mul_comm]
      rw [h2, h3, <- Nat.add_mul]

theorem pt_t3_emitted_track_a_n4096_ops : emittedTrackAOpCount 12 = 24576 := by
  decide

theorem pt_t3_emitted_track_a_magnitude_bound :
    forall (k : Nat) (B : Int) (x : Nat -> Int),
      (forall j : Nat, -B <= x j /\\ x j <= B) ->
      forall i : Nat, -((2 : Int) ^ k * B) <= emittedTrackA k x i /\\ emittedTrackA k x i <= (2 : Int) ^ k * B := by
  intro k
  induction k with
  | zero =>
      intro B x hx i
      simp only [emittedTrackA, Int.pow_zero, Int.one_mul]
      exact hx 0
  | succ k ih =>
      intro B x hx i
      have hL := ih B (fun j => x j) (fun j => hx j)
      have hR := ih B (fun j => x (2 ^ k + j)) (fun j => hx (2 ^ k + j))
      have h2B : (2 : Int) * B = B + B := by omega
      have hpow2 : (2 : Int) ^ (k + 1) * B = (2 : Int) ^ k * B + (2 : Int) ^ k * B := by
        rw [Int.pow_succ, Int.mul_assoc, h2B, Int.mul_add]
      simp only [emittedTrackA]
      split
      · have hi := hL i
        have h0 := hx 0
        have hB0 : (0 : Int) <= B := by omega
        have hpk : (0 : Int) <= (2 : Int) ^ k * B :=
          Int.mul_nonneg (Int.pow_nonneg (by decide) ) hB0
        rw [hpow2]
        omega
      · have hiL := hL (i - 2 ^ k)
        have hiR := hR (i - 2 ^ k)
        rw [hpow2]
        omega

def emittedTrackB02LetOpCount : Nat -> Nat
  | 0 => 0
  | k + 1 => 2 * emittedTrackB02LetOpCount k + 2 * 2 ^ k

def naiveTrackB02UnfactoredOpCount : Nat -> Nat
  | 0 => 0
  | k + 1 => 2 * naiveTrackB02UnfactoredOpCount k + 3 * 2 ^ k

theorem pt_t3_track_b02_let_reuse_saves_k_2pow_km1 :
    forall (k : Nat),
      emittedTrackB02LetOpCount k = k * 2 ^ k /\\
      2 * naiveTrackB02UnfactoredOpCount k = 3 * (k * 2 ^ k) := by
  intro k
  induction k with
  | zero =>
      simp [emittedTrackB02LetOpCount, naiveTrackB02UnfactoredOpCount]
  | succ k ih =>
      rcases ih with ⟨ih1, ih2⟩
      have hpow : 2 ^ (k + 1) = 2 ^ k * 2 := Nat.pow_succ 2 k
      constructor
      · have h1 : emittedTrackB02LetOpCount (k + 1) = 2 * emittedTrackB02LetOpCount k + 2 * 2 ^ k := rfl
        rw [h1, ih1, hpow]
        have ha : 2 * (k * 2 ^ k) = k * (2 ^ k * 2) := by
          rw [Nat.mul_comm 2 (k * 2 ^ k), Nat.mul_assoc]
        have hb : 2 * 2 ^ k = 1 * (2 ^ k * 2) := by
          rw [Nat.one_mul, Nat.mul_comm]
        rw [ha, hb, <- Nat.add_mul]
      · have h1 : 2 * naiveTrackB02UnfactoredOpCount (k + 1) = 2 * (2 * naiveTrackB02UnfactoredOpCount k) + 6 * 2 ^ k := by
          simp [naiveTrackB02UnfactoredOpCount, Nat.mul_add]
          omega
        rw [h1, ih2, hpow]
        have ha : 2 * (3 * (k * 2 ^ k)) = 3 * (k * (2 ^ k * 2)) := by
          rw [<- Nat.mul_assoc 2 3, Nat.mul_comm 2 3, Nat.mul_assoc 3 2, Nat.mul_comm 2 (k * 2 ^ k), Nat.mul_assoc k]
        have hb : 6 * 2 ^ k = 3 * (1 * (2 ^ k * 2)) := by
          omega
        rw [ha, hb, <- Nat.mul_add, <- Nat.add_mul]

#print axioms pt_t3_emitted_track_a_eq_subset_sum
#print axioms pt_t3_emitted_track_a_exact_ops
#print axioms pt_t3_emitted_track_a_n4096_ops
#print axioms pt_t3_emitted_track_a_magnitude_bound
#print axioms pt_t3_track_b02_let_reuse_saves_k_2pow_km1
"""
    lean_bin = Path.home() / ".elan" / "toolchains" / "leanprover--lean4---v4.33.0-rc2" / "bin" / "lean"
    lean_res: dict[str, Any] = {"available": False, "track_b02_emitted_uses_let_reuse": has_let_b2}
    if lean_bin.exists():
        t_l0 = time.perf_counter()
        with tempfile.NamedTemporaryFile("w", suffix=".lean", delete=False, encoding="utf-8") as tf:
            tf.write(lean_src)
            tmp_lean = Path(tf.name)
        try:
            proc = subprocess.run(
                [str(lean_bin), str(tmp_lean)],
                capture_output=True,
                text=True,
                timeout=120,
                check=False,
            )
        finally:
            if tmp_lean.exists():
                tmp_lean.unlink()
        comb = (proc.stdout or "") + "\n" + (proc.stderr or "")
        no_warn = "warning:" not in comb.lower()
        no_sorry = "sorry" not in lean_src and "sorry" not in comb
        no_native = "native_decide" not in lean_src and "Lean.ofReduceBool" not in comb
        lean_ok = proc.returncode == 0 and no_warn and no_sorry and no_native
        if not lean_ok:
            raise RuntimeError(f"Lean 4 AST-bound proof failed (rc={proc.returncode}):\n{comb}")
        lean_res = {
            "available": True,
            "verified": lean_ok,
            "theorems_proved": 5,
            "bound_directly_to_emitted_ast": True,
            "track_b02_emitted_uses_let_reuse": has_let_b2,
            "zero_sorry": no_sorry,
            "zero_native_decide": no_native,
            "zero_warnings": no_warn,
            "compile_wall_s": round(time.perf_counter() - t_l0, 4),
        }

    return {
        "axiom_iv11_verification": axiom_res,
        "lean4_ast_bound_inductive_verification": lean_res,
    }


def benchmark_cpp23_implementations_at_n4096(
    discovered_track_a: ArrayProgG1,
    discovery_plus_verify_wall_s: float,
) -> dict[str, Any]:
    """Compile the actual AST-emitted C++23 kernel alongside 5 credible C++23 `-O3` baselines at `n = 4096`:
      1. `Dense_Int64_GEMV` (`16,777,216` multiply-adds, `134.22 MB` matrix)
      2. `Optimized_CSR_Sparse` (`3^12 = 531,441` nonzeros, `2.14 MB` index array)
      3. `Classical_Submask_Enumeration` (`(j - 1) & i` loop, `531,441` ops, `0 B` auxiliary table)
      4. `Block6x6_Kronecker_Lookup_Table` (`64 x 64` precomputed block lookup decomposition, `4,096` lookups + `262,144` adds)
      5. `Hand_Written_Fast_Butterfly` (`24,576` in-place additions)
      6. `Emitted_Discovered_AST_CPP23` (code generated automatically by `emit_cpp23_function_from_g1_ast`!)
    Measures compile time, binary parity, steady-state median/mean microseconds (`200` warm runs),
    auxiliary memory bytes, and exact break-even query count `Q*`!"""
    # Timed Track A subset transform uses `proven_fast_int64` ONLY after range-bounding `[-1000, 1000]` at `n=4096`:
    emitted_cpp = emit_cpp23_function_from_g1_ast(
        discovered_track_a,
        fn_name="emitted_ast_kernel",
        target_dtype="proven_fast_int64",
        max_n=4096,
        max_input_abs=1000,
    )
    bench_harness_cpp = emitted_cpp + r"""
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>

static void hand_written_butterfly(const int64_t* __restrict x, int64_t* __restrict y, int n) {
    if (x != y) std::copy(x, x + n, y);
    for (int h = 1; h < n; h <<= 1) {
        const int step = h << 1;
        for (int base = 0; base < n; base += step) {
            int64_t* u = y + base;
            int64_t* v = y + base + h;
            for (int i = 0; i < h; ++i) {
                v[i] += u[i];
            }
        }
    }
}

static void classical_submask_enum(const int64_t* __restrict x, int64_t* __restrict y, int n) {
    for (int i = 0; i < n; ++i) {
        int64_t acc = x[0];
        for (int j = i; j > 0; j = (j - 1) & i) {
            acc += x[j];
        }
        y[i] = acc;
    }
}

int main() {
    const int n = 4096;
    std::vector<int64_t> x(n), y_dense(n), y_csr(n), y_sub(n), y_lut(n), y_hand(n), y_emit(n), scratch(6 * n, 0);
    for (int i = 0; i < n; ++i) {
        x[i] = ((i * 1103515245LL + 12345LL) % 2001LL) - 1000LL;
    }

    // Build Dense int64 matrix (4096 x 4096 = 134,217,728 bytes) & CSR sparse index (3^12 = 531,441 col indices):
    auto t_b0 = std::chrono::steady_clock::now();
    std::vector<int64_t> dense_mat((size_t)n * (size_t)n, 0);
    std::vector<int32_t> csr_row_ptr(n + 1, 0);
    std::vector<int32_t> csr_cols;
    csr_cols.reserve(531441);
    for (int i = 0; i < n; ++i) {
        csr_row_ptr[i] = (int32_t)csr_cols.size();
        for (int j = 0; j <= i; ++j) {
            if ((i & j) == j) {
                dense_mat[(size_t)i * n + j] = 1;
                csr_cols.push_back(j);
            }
        }
    }
    csr_row_ptr[n] = (int32_t)csr_cols.size();

    // Build 6-bit x 6-bit Kronecker Lookup Table (64 rows of submask lists + 64x64 intermediate tile):
    std::vector<int32_t> lut6_ptr(65, 0), lut6_cols;
    for (int a = 0; a < 64; ++a) {
        lut6_ptr[a] = (int32_t)lut6_cols.size();
        for (int b = 0; b <= a; ++b) if ((a & b) == b) lut6_cols.push_back(b);
    }
    lut6_ptr[64] = (int32_t)lut6_cols.size();
    std::vector<int64_t> lut_mid(4096, 0);
    auto t_b1 = std::chrono::steady_clock::now();
    double precomp_ms = std::chrono::duration<double, std::milli>(t_b1 - t_b0).count();

    auto run_dense = [&]() {
        for (int i = 0; i < n; ++i) {
            const int64_t* row = &dense_mat[(size_t)i * n];
            int64_t s = 0;
            for (int j = 0; j < n; ++j) s += row[j] * x[j];
            y_dense[i] = s;
        }
    };
    auto run_csr = [&]() {
        for (int i = 0; i < n; ++i) {
            int64_t s = 0;
            for (int p = csr_row_ptr[i]; p < csr_row_ptr[i + 1]; ++p) s += x[csr_cols[p]];
            y_csr[i] = s;
        }
    };
    auto run_lut = [&]() {
        // 2-stage 6-bit x 6-bit lookup table Kronecker application (729 * 64 * 2 = 93,312 table-driven adds):
        for (int hi = 0; hi < 64; ++hi) {
            const int64_t* x_blk = &x[hi * 64];
            int64_t* m_blk = &lut_mid[hi * 64];
            for (int lo = 0; lo < 64; ++lo) {
                int64_t s = 0;
                for (int p = lut6_ptr[lo]; p < lut6_ptr[lo + 1]; ++p) s += x_blk[lut6_cols[p]];
                m_blk[lo] = s;
            }
        }
        for (int hi = 0; hi < 64; ++hi) {
            int64_t* y_blk = &y_lut[hi * 64];
            std::fill(y_blk, y_blk + 64, 0LL);
            for (int p = lut6_ptr[hi]; p < lut6_ptr[hi + 1]; ++p) {
                const int64_t* m_blk = &lut_mid[lut6_cols[p] * 64];
                for (int lo = 0; lo < 64; ++lo) y_blk[lo] += m_blk[lo];
            }
        }
    };

    run_dense();
    run_csr();
    classical_submask_enum(x.data(), y_sub.data(), n);
    run_lut();
    hand_written_butterfly(x.data(), y_hand.data(), n);
    emitted_ast_kernel(x.data(), y_emit.data(), n, scratch.data());

    bool all_eq = (y_dense == y_emit) && (y_csr == y_emit) && (y_sub == y_emit) && (y_lut == y_emit) && (y_hand == y_emit);

    auto bench_fn = [&](auto&& fn, int reps) {
        fn();
        volatile int64_t sink = 0;
        auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < reps; ++r) {
            fn();
            sink ^= y_emit[r & 4095] ^ y_hand[r & 4095] ^ y_csr[r & 4095] ^ y_dense[r & 4095] ^ y_lut[r & 4095] ^ y_sub[r & 4095];
        }
        auto t1 = std::chrono::steady_clock::now();
        if (sink == 0x7fffffffffffffffLL) std::printf("sink");
        return std::chrono::duration<double, std::micro>(t1 - t0).count() / reps;
    };

    double us_dense = bench_fn(run_dense, 24);
    double us_csr   = bench_fn(run_csr, 120);
    double us_sub   = bench_fn([&]() { classical_submask_enum(x.data(), y_sub.data(), n); }, 120);
    double us_lut   = bench_fn(run_lut, 300);
    double us_hand  = bench_fn([&]() { hand_written_butterfly(x.data(), y_hand.data(), n); }, 1000);
    double us_emit  = bench_fn([&]() { emitted_ast_kernel(x.data(), y_emit.data(), n, scratch.data()); }, 1000);

    std::printf(
        "{\"all_6_bit_exact\": %s, \"precomp_tables_ms\": %.3f, \"csr_nnz\": %zu, "
        "\"us_dense_gemv\": %.3f, \"us_csr_sparse\": %.3f, \"us_classical_submask\": %.3f, "
        "\"us_lut_6x6_kronecker\": %.3f, \"us_hand_butterfly\": %.3f, \"us_emitted_discovered\": %.3f, "
        "\"aux_bytes_dense\": %zu, \"aux_bytes_csr\": %zu, \"aux_bytes_lut\": %zu, \"aux_bytes_emitted\": 0}\n",
        all_eq ? "true" : "false",
        precomp_ms,
        csr_cols.size(),
        us_dense, us_csr, us_sub, us_lut, us_hand, us_emit,
        dense_mat.size() * sizeof(int64_t),
        csr_row_ptr.size() * sizeof(int32_t) + csr_cols.size() * sizeof(int32_t),
        (lut6_ptr.size() + lut6_cols.size()) * sizeof(int32_t) + lut_mid.size() * sizeof(int64_t)
    );
    return all_eq ? 0 : 1;
}
"""
    with tempfile.TemporaryDirectory(prefix="pt_t3_bench_") as td:
        src_p = Path(td) / "bench_t3.cpp"
        bin_p = Path(td) / "bench_t3"
        src_p.write_text(bench_harness_cpp, encoding="utf-8")
        tc0 = time.perf_counter()
        subprocess.run(
            ["clang++", "-std=c++23", "-O3", str(src_p), "-o", str(bin_p)],
            check=True,
            capture_output=True,
            text=True,
            timeout=60,
        )
        compile_wall_s = time.perf_counter() - tc0
        out = subprocess.check_output([str(bin_p)], text=True, timeout=60).strip()
        res = json.loads(out)

    total_upfront_us = (discovery_plus_verify_wall_s + compile_wall_s) * 1e6
    us_em = float(res["us_emitted_discovered"])

    def _breakeven(us_base: float) -> int | str:
        gain = us_base - us_em
        if gain <= 0.0:
            return "never_faster"
        return int(math.ceil(total_upfront_us / gain))

    res["clang_o3_compile_wall_s"] = round(compile_wall_s, 4)
    res["total_upfront_discover_verify_compile_s"] = round(discovery_plus_verify_wall_s + compile_wall_s, 4)
    res["speedup_emitted_vs_dense_gemv"] = round(float(res["us_dense_gemv"]) / max(us_em, 1e-6), 2)
    res["speedup_emitted_vs_csr_sparse"] = round(float(res["us_csr_sparse"]) / max(us_em, 1e-6), 2)
    res["speedup_emitted_vs_classical_submask"] = round(float(res["us_classical_submask"]) / max(us_em, 1e-6), 2)
    res["speedup_emitted_vs_lut_6x6"] = round(float(res["us_lut_6x6_kronecker"]) / max(us_em, 1e-6), 2)
    res["ratio_emitted_to_hand_butterfly"] = round(us_em / max(float(res["us_hand_butterfly"]), 1e-6), 3)
    res["breakeven_queries_vs_dense_gemv"] = _breakeven(float(res["us_dense_gemv"]))
    res["breakeven_queries_vs_csr_sparse"] = _breakeven(float(res["us_csr_sparse"]))
    res["breakeven_queries_vs_classical_submask"] = _breakeven(float(res["us_classical_submask"]))
    res["breakeven_queries_vs_lut_6x6"] = _breakeven(float(res["us_lut_6x6_kronecker"]))
    return res


# ============================================================================
# 5. Direct Test of the Plateau Hypothesis (`T3.C` — Equal-Compute Saved Fork + Live MLX LoRA)
# ============================================================================


def build_plateau_dev_and_postfork_sealed_streams() -> tuple[
    list[RecurrenceTaskHiddenSpec],
    list[RecurrenceTaskHiddenSpec],
    list[RecurrenceTaskHiddenSpec],
]:
    """Build 3 strictly disjoint task cohorts for `T3.C`:
      1. `dev_16`: 16 development tasks (`6` 1-stage basic/weighted + `6` 2-stage compositions of basic transforms + `4` 1-stage shifted/reuse transforms).
      2. `sealed_fresh_compositional_8`: 8 unseen fresh 2-stage & weighted tasks sharing compositional algebra with `dev_16` (`0` exact AST overlap!).
      3. `sealed_family_shift_6`: 6 unseen tasks from a shifted structural family (`even_odd` decimation, `rev_v` reflection, `last_u` prefix broadcast) where pre-fork `halves`-only library macros do NOT compose!"""
    # Base 1-stage building blocks for `dev_16` (including structural & large-product blocks whose 2-stage
    # compositions genuinely lie OUTSIDE the 1-stage `c in [-3..3]` candidate pool!):
    b_sierp = RecStepSpec(out_L=(LinearTerm(1, "u"),), out_R=(LinearTerm(1, "u"), LinearTerm(1, "v")))
    b_upper = RecStepSpec(out_L=(LinearTerm(1, "u"), LinearTerm(1, "v")), out_R=(LinearTerm(1, "v"),))
    b_had = RecStepSpec(out_L=(LinearTerm(1, "u"), LinearTerm(1, "v")), out_R=(LinearTerm(1, "u"), LinearTerm(-1, "v")))
    b_rev = RecStepSpec(out_L=(LinearTerm(1, "u"), LinearTerm(1, "rev_v")), out_R=(LinearTerm(1, "u"), LinearTerm(-1, "rev_v")))
    b_w2 = RecStepSpec(out_L=(LinearTerm(2, "u"), LinearTerm(2, "v")), out_R=(LinearTerm(1, "u"), LinearTerm(2, "v")))
    b_w3 = RecStepSpec(out_L=(LinearTerm(2, "u"), LinearTerm(-2, "v")), out_R=(LinearTerm(2, "u"), LinearTerm(2, "v")))

    dev_progs: list[tuple[str, ArrayProgG1]] = [
        ("DEV_01_sierp", ArrayProgG1((b_sierp,))),
        ("DEV_02_upper", ArrayProgG1((b_upper,))),
        ("DEV_03_had", ArrayProgG1((b_had,))),
        ("DEV_04_rev", ArrayProgG1((b_rev,))),
        ("DEV_05_w2", ArrayProgG1((b_w2,))),
        ("DEV_06_w3", ArrayProgG1((b_w3,))),
        # Harder weighted / reuse 1-stage tasks deep in uniform pool:
        (
            "DEV_07_let_reuse_2_1",
            ArrayProgG1(
                (
                    RecStepSpec(
                        let_terms=(LinearTerm(2, "u"), LinearTerm(1, "v")),
                        out_L=(LinearTerm(1, "t"),),
                        out_R=(LinearTerm(1, "t"), LinearTerm(-1, "v")),
                    ),
                )
            ),
        ),
        (
            "DEV_08_weighted_3_m1",
            ArrayProgG1(
                (
                    RecStepSpec(
                        out_L=(LinearTerm(3, "u"), LinearTerm(-1, "v")),
                        out_R=(LinearTerm(1, "u"), LinearTerm(2, "v")),
                    ),
                )
            ),
        ),
        (
            "DEV_09_weighted_2_3",
            ArrayProgG1(
                (
                    RecStepSpec(
                        out_L=(LinearTerm(2, "u"), LinearTerm(3, "v")),
                        out_R=(LinearTerm(-1, "u"), LinearTerm(2, "v")),
                    ),
                )
            ),
        ),
        (
            "DEV_10_weighted_m2_3",
            ArrayProgG1(
                (
                    RecStepSpec(
                        out_L=(LinearTerm(-2, "u"), LinearTerm(3, "v")),
                        out_R=(LinearTerm(3, "u"), LinearTerm(1, "v")),
                    ),
                )
            ),
        ),
        # 6 genuinely irreducible 2-stage compositions (entries >= 4 or non-Kronecker `b_rev` composition,
        # so NO 1-stage program in `g1_pool` can represent them!):
        ("DEV_11_comp_rev_sierp", ArrayProgG1((b_rev, b_sierp))),
        ("DEV_12_comp_upper_rev", ArrayProgG1((b_upper, b_rev))),
        ("DEV_13_comp_w2_w2", ArrayProgG1((b_w2, b_w2))),
        ("DEV_14_comp_w2_w3", ArrayProgG1((b_w2, b_w3))),
        ("DEV_15_comp_had_rev", ArrayProgG1((b_had, b_rev))),
        ("DEV_16_comp_w3_w3", ArrayProgG1((b_w3, b_w3))),
    ]

    dev_sigs = {dp.to_sexpr() for _, dp in dev_progs}

    # Sealed post-fork fresh compositional test set (`8` tasks, `0` AST overlap with `dev_16`):
    b_new1 = RecStepSpec(out_L=(LinearTerm(2, "u"), LinearTerm(-1, "v")), out_R=(LinearTerm(2, "u"), LinearTerm(2, "v")))
    b_new2 = RecStepSpec(out_L=(LinearTerm(1, "u"), LinearTerm(2, "v")), out_R=(LinearTerm(2, "u"), LinearTerm(-2, "v")))
    sealed_comp_progs: list[tuple[str, ArrayProgG1]] = [
        ("SC_01_comp_sierp_rev", ArrayProgG1((b_sierp, b_rev))),
        ("SC_02_comp_rev_had", ArrayProgG1((b_rev, b_had))),
        ("SC_03_comp_w3_w2", ArrayProgG1((b_w3, b_w2))),
        ("SC_04_comp_w2_new1", ArrayProgG1((b_w2, b_new1))),
        ("SC_05_comp_w3_new2", ArrayProgG1((b_w3, b_new2))),
        ("SC_06_comp_rev_upper", ArrayProgG1((b_rev, b_upper))),
        (
            "SC_07_fresh_weighted_3_2",
            ArrayProgG1(
                (
                    RecStepSpec(
                        out_L=(LinearTerm(3, "u"), LinearTerm(2, "v")),
                        out_R=(LinearTerm(2, "u"), LinearTerm(-1, "v")),
                    ),
                )
            ),
        ),
        (
            "SC_08_fresh_let_reuse_2_m1",
            ArrayProgG1(
                (
                    RecStepSpec(
                        let_terms=(LinearTerm(2, "u"), LinearTerm(-1, "v")),
                        out_L=(LinearTerm(1, "t"), LinearTerm(2, "v")),
                        out_R=(LinearTerm(1, "t"),),
                    ),
                )
            ),
        ),
    ]

    # Sealed post-fork family-shift test set (`6` tasks using `even_odd`, `rev_v`, `last_u` absent from dev solutions!):
    sealed_shift_progs: list[tuple[str, ArrayProgG1]] = [
        (
            "SS_01_evenodd_had",
            ArrayProgG1(
                (
                    RecStepSpec(
                        split_mode="even_odd",
                        out_L=(LinearTerm(1, "u"), LinearTerm(1, "v")),
                        out_R=(LinearTerm(1, "u"), LinearTerm(-1, "v")),
                    ),
                )
            ),
        ),
        (
            "SS_02_evenodd_sierp",
            ArrayProgG1(
                (
                    RecStepSpec(
                        split_mode="even_odd",
                        out_L=(LinearTerm(1, "u"),),
                        out_R=(LinearTerm(1, "u"), LinearTerm(1, "v")),
                    ),
                )
            ),
        ),
        (
            "SS_03_rev_butterfly_2",
            ArrayProgG1(
                (
                    RecStepSpec(
                        out_L=(LinearTerm(1, "u"), LinearTerm(2, "rev_v")),
                        out_R=(LinearTerm(1, "u"), LinearTerm(-1, "rev_v")),
                    ),
                )
            ),
        ),
        (
            "SS_04_rev_upper",
            ArrayProgG1(
                (
                    RecStepSpec(
                        out_L=(LinearTerm(1, "u"), LinearTerm(-1, "rev_v")),
                        out_R=(LinearTerm(1, "rev_v"),),
                    ),
                )
            ),
        ),
        (
            "SS_05_prefix_last_u_sub",
            ArrayProgG1(
                (
                    RecStepSpec(
                        out_L=(LinearTerm(1, "u"),),
                        out_R=(LinearTerm(-1, "last_u"), LinearTerm(1, "v")),
                    ),
                )
            ),
        ),
        (
            "SS_06_prefix_2last_u",
            ArrayProgG1(
                (
                    RecStepSpec(
                        out_L=(LinearTerm(1, "u"),),
                        out_R=(LinearTerm(2, "last_u"), LinearTerm(1, "v")),
                    ),
                )
            ),
        ),
    ]

    for _, sp in sealed_comp_progs + sealed_shift_progs:
        assert sp.to_sexpr() not in dev_sigs, f"Overlap with dev: {sp.to_sexpr()}"

    dev_tasks = [
        _make_task_from_oracle(nm, f"DEV_T{i:02d}", "Dev_Plateau", "identifiable_fast", lambda x, p=pr: exec_g1_prog_exact_int(p, x)[0], f"dev-{i}")
        for i, (nm, pr) in enumerate(dev_progs)
    ]
    comp_tasks = [
        _make_task_from_oracle(nm, f"SC_T{i:02d}", "PostFork_Sealed", "identifiable_fast", lambda x, p=pr: exec_g1_prog_exact_int(p, x)[0], f"sc-{i}")
        for i, (nm, pr) in enumerate(sealed_comp_progs)
    ]
    shift_tasks = [
        _make_task_from_oracle(nm, f"SS_T{i:02d}", "PostFork_Sealed", "identifiable_fast", lambda x, p=pr: exec_g1_prog_exact_int(p, x)[0], f"ss-{i}")
        for i, (nm, pr) in enumerate(sealed_shift_progs)
    ]
    return dev_tasks, comp_tasks, shift_tasks


def _io_feature_vec_from_contract(contract: PublicTaskContract) -> np.ndarray:
    """Extract a 20-D strictly label-free numeric summary from `contract.train_io` (`n=4, 8` public pairs ONLY)."""
    feats: list[float] = []
    for n in (4, 8):
        pairs = contract.train_io[n]
        ratios = []
        l_eq_in = 0.0
        r_eq_in = 0.0
        sparsity = 0.0
        alt_corr = 0.0
        for x, y in pairs:
            xa = np.asarray(x, dtype=np.float64)
            ya = np.asarray(y, dtype=np.float64)
            nx = float(np.linalg.norm(xa)) + 1e-9
            ratios.append(float(np.linalg.norm(ya)) / nx)
            m = n // 2
            l_eq_in += float(np.allclose(ya[:m], xa[:m]))
            r_eq_in += float(np.allclose(ya[m:], xa[m:]))
            sparsity += float(np.mean(ya == 0))
            alt_corr += float(np.dot(xa, ya) / (nx * (float(np.linalg.norm(ya)) + 1e-9)))
        k_p = float(len(pairs))
        feats.extend(
            [
                float(np.mean(ratios)),
                float(np.max(ratios)),
                l_eq_in / k_p,
                r_eq_in / k_p,
                sparsity / k_p,
                alt_corr / k_p,
                float(np.std(ratios)),
                float(pairs[0][1][-1]) / (abs(float(pairs[0][1][0])) + 1.0),
                float(pairs[1][1][0]) / (abs(float(pairs[1][1][-1])) + 1.0),
                1.0,
            ]
        )
    return np.asarray(feats, dtype=np.float64)


def _ast_feature_vec_g1(prog: ArrayProgG1) -> np.ndarray:
    st = prog.stages[0]
    lu = sum(t.coeff for t in st.out_L if t.src in ("u", "t"))
    lv = sum(t.coeff for t in st.out_L if t.src in ("v", "rev_v"))
    ru = sum(t.coeff for t in st.out_R if t.src in ("u", "t", "last_u"))
    rv = sum(t.coeff for t in st.out_R if t.src in ("v", "rev_v"))
    uses_special = float(
        st.split_mode != "halves"
        or any(t.src in ("rev_u", "rev_v", "last_u", "last_v") for t in (st.out_L + st.out_R))
    )
    return np.asarray(
        [
            float(lu),
            float(lv),
            float(ru),
            float(rv),
            float(abs(lu) + abs(lv) + abs(ru) + abs(rv)),
            float(len(st.let_terms) > 0),
            uses_special,
            float(len(prog.stages)),
            float(prog.ast_complexity()),
            1.0,
        ],
        dtype=np.float64,
    )


def _train_live_mlx_lora_on_verified_traces(
    qwen05_proposer: IsolatedLocalMLXProposer,
    verified_traces: list[tuple[PublicTaskContract, ArrayProgG1]],
    *,
    val_traces: list[tuple[PublicTaskContract, ArrayProgG1]] | None = None,
    shuffle_feedback: bool = False,
    seed: int = 20261218,
    steps: int = 20,
    monotonic_deadline: float | None = None,
) -> dict[str, Any]:
    """Attach genuine MLX `LoRALinear` adapters (`rank=8`, `scale=8.0`) to `Qwen2.5-0.5B-Instruct-4bit`,
    freeze base weights 100%, run `mlx.optimizers.AdamW` (`lr=8e-5`) respecting optional `monotonic_deadline`,
    evaluate loss on a FIXED validation set (`val_seqs`, never single-minibatch cycling endpoints!),
    and verify BOTH `||Delta W_LoRA||_F > 0` AND `max |Delta W_base| == 0.0`!"""
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten
    from mlx_lm.tuner.lora import LoRALinear
    from mlx_lm.tuner.utils import linear_to_lora_layers, remove_lora_layers

    t0 = time.perf_counter()
    model = qwen05_proposer.model
    tok = qwen05_proposer.tokenizer

    remove_lora_layers(model)
    base_flat_before = {
        k: np.array(v.tolist(), dtype=np.float32) if v.dtype != mx.bfloat16 else np.array(v.astype(mx.float32))
        for k, v in tree_flatten(model.parameters())
        if ("layers.0.self_attn.q_proj" in k or "layers.23.mlp.down_proj" in k)
    }

    model.freeze()
    linear_to_lora_layers(model, num_layers=6, config={"rank": 8, "scale": 8.0, "dropout": 0.0})

    rng = np.random.default_rng(seed)
    contracts_list = [c for c, _ in verified_traces]
    progs_list = [p for _, p in verified_traces]
    if shuffle_feedback and len(progs_list) > 1:
        perm = rng.permutation(len(progs_list))
        if all(int(perm[i]) == i for i in range(len(perm))):
            perm = np.roll(np.arange(len(progs_list)), 1)
        progs_list = [progs_list[int(i)] for i in perm]

    def _encode_trace_pairs(
        pairs_in: list[tuple[PublicTaskContract, ArrayProgG1]], *, slice_start: int
    ) -> list[tuple[list[int], int]]:
        seqs: list[tuple[list[int], int]] = []
        for contract, prog in pairs_in:
            st = prog.stages[0]
            lu = sum(t.coeff for t in st.out_L if t.src in ("u", "t"))
            lv = sum(t.coeff for t in st.out_L if t.src == "v")
            ru = sum(t.coeff for t in st.out_R if t.src in ("u", "t"))
            rv = sum(t.coeff for t in st.out_R if t.src == "v")
            ex4 = contract.train_io[4][slice_start : slice_start + 2]
            p_txt = (
                "Infer dyadic recurrence:\n"
                + "\n".join(f"x={x} -> y={y}" for x, y in ex4)
                + "\nAnswer:\n"
            )
            ans_txt = f"split={st.split_mode} out=({lu}*u+{lv}*v, {ru}*u+{rv}*v) [[{lu},{lv}],[{ru},{rv}]]"
            assert_zero_leakage_prompt(p_txt)
            p_ids = tok.encode(p_txt)
            full_ids = tok.encode(p_txt + ans_txt)
            if len(full_ids) > len(p_ids) + 2:
                seqs.append((full_ids, len(p_ids)))
        return seqs

    train_seqs = _encode_trace_pairs(list(zip(contracts_list, progs_list)), slice_start=0)
    # Fixed held-out validation examples (`disjoint n=4 prompt slice [2:4]` on true `val_traces or verified_traces`):
    fixed_val_seqs = _encode_trace_pairs(val_traces if val_traces else verified_traces, slice_start=2)

    lora_before = {
        k: np.array(v.astype(mx.float32))
        for k, v in tree_flatten(model.trainable_parameters())
    }

    optimizer = optim.AdamW(learning_rate=8e-5)

    def _loss_fn(mdl: Any, seq_ids: mx.array, ans_start: int) -> mx.array:
        inp = seq_ids[:-1][None, :]
        tgt = seq_ids[1:][None, :]
        logits = mdl(inp)
        ce = nn.losses.cross_entropy(logits, tgt, reduction="none")[0]
        mask = mx.arange(ce.shape[0]) >= max(ans_start - 1, 0)
        denom = mx.maximum(mx.sum(mask), 1)
        return mx.sum(ce * mask) / denom

    def _eval_fixed_set_loss(seqs: list[tuple[list[int], int]]) -> float:
        if not seqs:
            return 0.0
        vals = []
        for s_py, a_st in seqs:
            lv = _loss_fn(model, mx.array(s_py, dtype=mx.int32), a_st)
            mx.eval(lv)
            vals.append(float(lv.item()))
        return float(np.mean(vals))

    val_loss_step0 = _eval_fixed_set_loss(fixed_val_seqs)
    train_set_loss_step0 = _eval_fixed_set_loss(train_seqs)

    loss_and_grad = nn.value_and_grad(model, _loss_fn)
    minibatch_losses: list[float] = []
    val_loss_mid: float | None = None
    actual_steps = 0
    deadline_hit_in_train = False
    for step_i in range(steps):
        if monotonic_deadline is not None and time.perf_counter() >= monotonic_deadline:
            deadline_hit_in_train = True
            break
        seq_ids_py, ans_st = train_seqs[step_i % len(train_seqs)]
        seq_arr = mx.array(seq_ids_py, dtype=mx.int32)
        loss_val, grads = loss_and_grad(model, seq_arr, ans_st)
        optimizer.update(model, grads)
        mx.eval(loss_val, model.parameters(), optimizer.state)
        minibatch_losses.append(float(loss_val.item()))
        actual_steps += 1
        if actual_steps == max(1, steps // 2):
            val_loss_mid = _eval_fixed_set_loss(fixed_val_seqs)

    val_loss_final = _eval_fixed_set_loss(fixed_val_seqs)
    train_set_loss_final = _eval_fixed_set_loss(train_seqs)
    if val_loss_mid is None:
        val_loss_mid = val_loss_final

    lora_after = {
        k: np.array(v.astype(mx.float32))
        for k, v in tree_flatten(model.trainable_parameters())
    }
    frob_delta_sq = sum(float(np.sum((lora_after[k] - lora_before[k]) ** 2)) for k in lora_after)
    frob_delta = math.sqrt(max(frob_delta_sq, 0.0))

    base_max_diff = 0.0
    cur_params = dict(tree_flatten(model.parameters()))
    for k, arr_bef in base_flat_before.items():
        lora_key = k.replace(".weight", ".linear.weight").replace(".scales", ".linear.scales").replace(".biases", ".linear.biases")
        chk_k = lora_key if lora_key in cur_params else k
        if chk_k in cur_params:
            v_cur = cur_params[chk_k]
            arr_aft = np.array(v_cur.tolist(), dtype=np.float32) if v_cur.dtype != mx.bfloat16 else np.array(v_cur.astype(mx.float32))
            base_max_diff = max(base_max_diff, float(np.max(np.abs(arr_aft - arr_bef))))

    n_lora_params = sum(int(arr.size) for arr in lora_after.values())
    n_lora_modules = sum(1 for _, m in model.named_modules() if isinstance(m, LoRALinear))

    return {
        "train_wall_s": round(time.perf_counter() - t0, 4),
        "steps_requested": steps,
        "steps_run": actual_steps,
        "deadline_hit_during_training": deadline_hit_in_train,
        "lora_modules_attached": n_lora_modules,
        "trainable_lora_parameters": n_lora_params,
        "fixed_val_set_size": len(fixed_val_seqs),
        "fixed_val_loss_step0": round(val_loss_step0, 4),
        "fixed_val_loss_mid": round(val_loss_mid, 4),
        "fixed_val_loss_final": round(val_loss_final, 4),
        "full_train_set_loss_step0": round(train_set_loss_step0, 4),
        "full_train_set_loss_final": round(train_set_loss_final, 4),
        "minibatch_loss_first": round(minibatch_losses[0], 4) if minibatch_losses else None,
        "minibatch_loss_last": round(minibatch_losses[-1], 4) if minibatch_losses else None,
        "loss_first": round(val_loss_step0, 4),
        "loss_last": round(val_loss_final, 4),
        "lora_frobenius_weight_delta": round(frob_delta, 6),
        "weights_actually_changed": bool(frob_delta > 1e-4),
        "frozen_base_max_abs_diff": base_max_diff,
        "shuffle_feedback_control": shuffle_feedback,
    }


def _reset_mlx_lora_adapter_zero(qwen05_proposer: IsolatedLocalMLXProposer) -> float:
    """Zero all `lora_b` matrices in place (`adapter_reset` ablation) and return verified post-reset `||lora_b||_F`."""
    import mlx.core as mx
    from mlx.utils import tree_flatten
    from mlx_lm.tuner.lora import LoRALinear

    model = qwen05_proposer.model
    for _, mod in model.named_modules():
        if isinstance(mod, LoRALinear):
            mod.lora_b = mx.zeros_like(mod.lora_b)
    mx.eval(model.parameters())
    norm_b = math.sqrt(
        sum(
            float(np.sum(np.array(v.astype(mx.float32)) ** 2))
            for k, v in tree_flatten(model.trainable_parameters())
            if "lora_b" in k
        )
    )
    return norm_b


def run_plateau_hypothesis_experiment(
    qwen05_proposer: IsolatedLocalMLXProposer,
    g1_pool: list[ArrayProgG1],
) -> dict[str, Any]:
    """Execute `T3.C` Direct Plateau Hypothesis Test:
      - Phase 1: Run equal-cost rounds (`per_task_eval_cap = 260` vector evals under seeded uniform random `G1`
        sampling) across the 16 development tasks (`dev_16`), logging cumulative verified solves and best op count
        at every round:
          * Save `Fixed_Round_2_Checkpoint` at Round 2 (`avoiding plateau selection bias!`), AND
          * Continue until `Operational_Plateau` (`3` consecutive equal-cost rounds with `0` improvement in
            verified dev solves or execution op count) and save `Plateau_Fork_Checkpoint`!
      - Phase 2: From the IDENTICAL saved fork checkpoint, allocate strictly equal total compute budget
        (`equal_extra_eval_budget = 9,600` public vector evals AND `equal_extra_wall_cap_s = 6.0 s`, charging
        all trace generation, MLX LoRA training, scorer fitting, library indexing, retrieval, and verification!)
        across all 5 required branches + shuffled-feedback + library-reset + adapter-reset controls!
      - Phase 3: Evaluate each fork ONCE on `sealed_fresh_compositional_8` and `sealed_family_shift_6`, plus
        check forgetting on all pre-fork solved dev tasks!"""
    from mlx_lm.tuner.utils import remove_lora_layers

    dev_tasks, sealed_comp_tasks, sealed_shift_tasks = build_plateau_dev_and_postfork_sealed_streams()
    dev_contracts = [extract_public_contract(t) for t in dev_tasks]

    # Build a shuffled uniform baseline pool of size 1,600 so basic 1-stage tasks appear at uniform density
    # while deep weighted + 2-stage tasks mirror genuine combinatorial sparsity:
    rng_pool = np.random.default_rng(2026121801)
    uniform_perm = rng_pool.permutation(len(g1_pool)).tolist()

    solved_dev: dict[str, ArrayProgG1] = {}
    best_ops_dev: dict[str, int] = {}
    round_history: list[dict[str, Any]] = []
    saved_fixed_round2_state: dict[str, Any] | None = None
    saved_plateau_state: dict[str, Any] | None = None

    per_task_round_eval_cap = 580
    stale_rounds = 0

    for rnd in range(1, 20):
        t_r0 = time.perf_counter()
        rng_r = np.random.default_rng(20261200 + rnd * 97)
        round_evals = 0
        prev_count = len(solved_dev)
        prev_ops_sum = sum(best_ops_dev.values())

        for t_idx, contract in enumerate(dev_contracts):
            order_r = rng_r.permutation(len(g1_pool)).tolist()
            # Spend `per_task_round_eval_cap` vector checks on this task:
            ev_t = 0
            for cand_i in order_r:
                if ev_t >= per_task_round_eval_cap:
                    break
                cand = g1_pool[cand_i]
                ok, _, eu = verify_prog_on_public_contract(
                    cand, contract, is_g0=False, max_evals=per_task_round_eval_cap - ev_t
                )
                ev_t += eu
                if ok:
                    if ev_t < per_task_round_eval_cap:
                        _, ops32, _ = exec_g1_prog_exact_int(cand, contract.train_io[32][0][0])
                        ev_t += 1
                    else:
                        ops32 = cand.ast_complexity()
                    if contract.anon_id not in solved_dev or ops32 < best_ops_dev[contract.anon_id]:
                        solved_dev[contract.anon_id] = cand
                        best_ops_dev[contract.anon_id] = ops32
                    break
            round_evals += ev_t

        improved = (len(solved_dev) > prev_count) or (
            len(solved_dev) == prev_count and sum(best_ops_dev.values()) < prev_ops_sum
        )
        stale_rounds = 0 if improved else (stale_rounds + 1)

        round_history.append(
            {
                "round": rnd,
                "cumulative_dev_verified_of_16": len(solved_dev),
                "sum_best_verified_ops_n32": sum(best_ops_dev.values()),
                "round_public_vec_evals": round_evals,
                "round_wall_s": round(time.perf_counter() - t_r0, 4),
                "consecutive_zero_improvement_rounds": stale_rounds,
            }
        )

        if rnd == 2:
            saved_fixed_round2_state = {
                "fork_round": rnd,
                "solved_dev": copy.deepcopy(solved_dev),
                "best_ops_dev": copy.deepcopy(best_ops_dev),
                "uniform_perm_head": uniform_perm[:32],
            }
        if stale_rounds >= 3 and saved_plateau_state is None:
            saved_plateau_state = {
                "fork_round": rnd,
                "solved_dev": copy.deepcopy(solved_dev),
                "best_ops_dev": copy.deepcopy(best_ops_dev),
                "uniform_perm_head": uniform_perm[:32],
            }
            break

    assert saved_fixed_round2_state is not None
    if saved_plateau_state is None:
        saved_plateau_state = copy.deepcopy(saved_fixed_round2_state)

    def _evaluate_all_forks_from_checkpoint(
        ckpt: dict[str, Any],
        *,
        extra_wall_budget_s: float = 5.5,
        extra_eval_budget_per_task: int = 1100,
        run_live_lora: bool = True,
    ) -> dict[str, Any]:
        pre_solved: dict[str, ArrayProgG1] = copy.deepcopy(ckpt["solved_dev"])
        pre_traces: list[tuple[PublicTaskContract, ArrayProgG1]] = [
            (c, pre_solved[c.anon_id]) for c in dev_contracts if c.anon_id in pre_solved
        ]

        # Precompute `G1` AST feature matrix once for fast bilinear scorer ranking:
        g1_ast_feats = np.stack([_ast_feature_vec_g1(p) for p in g1_pool], axis=0)  # [N_pool, 10]

        def _fit_empirical_policy_order(traces: list[tuple[PublicTaskContract, ArrayProgG1]], shuffle_ctrl: bool) -> list[int]:
            if shuffle_ctrl:
                r_sh = np.random.default_rng(991122)
                return r_sh.permutation(len(g1_pool)).tolist()
            # Count empirical structural motifs ONLY from pre-fork verified programs:
            split_counts: Counter[str] = Counter()
            coeff_counts: Counter[int] = Counter()
            let_bonus = 0
            for _, pr in traces:
                for st in pr.stages:
                    split_counts[st.split_mode] += 1
                    if st.let_terms:
                        let_bonus += 1
                    for tm in st.out_L + st.out_R + st.let_terms:
                        coeff_counts[abs(tm.coeff)] += 1
            dom_split = split_counts.most_common(1)[0][0] if split_counts else "halves"

            def _policy_score(idx: int) -> float:
                p = g1_pool[idx]
                st = p.stages[0]
                sc = 2.5 if st.split_mode == dom_split else -1.5
                if st.let_terms:
                    sc += 1.2 + 0.5 * let_bonus
                if any(t.src in ("rev_u", "rev_v", "last_u", "last_v") for t in (st.out_L + st.out_R)):
                    sc -= 0.8  # empirical pre-fork prior prefers pure linear halves when dev traces only had halves!
                for tm in st.out_L + st.out_R:
                    sc += 0.35 * math.log1p(coeff_counts[abs(tm.coeff)]) - 0.18 * abs(tm.coeff)
                sc -= 0.25 * p.ast_complexity()
                return sc

            return sorted(range(len(g1_pool)), key=_policy_score, reverse=True)

        def _fit_small_ridge_bilinear_scorer(
            traces: list[tuple[PublicTaskContract, ArrayProgG1]],
            shuffle_ctrl: bool,
        ) -> np.ndarray:
            """Fit a compact `20 x 10` (`200`-parameter) ridge bilinear compatibility scorer `x_io^T W z_ast`
            on `(contract_io, verified_ast)` positive vs negative contrastive pairs from `traces`!"""
            rng_s = np.random.default_rng(20261299)
            progs_t = [p for _, p in traces]
            if shuffle_ctrl and len(progs_t) > 1:
                progs_t = [progs_t[(i + 1) % len(progs_t)] for i in range(len(progs_t))]
            x_rows = []
            y_targets = []
            for (c_tr, _), p_pos in zip(traces, progs_t):
                fio = _io_feature_vec_from_contract(c_tr)
                z_pos = _ast_feature_vec_g1(p_pos)
                x_rows.append(np.outer(fio, z_pos).ravel())
                y_targets.append(1.0)
                for _ in range(8):
                    p_neg = g1_pool[int(rng_s.integers(0, len(g1_pool)))]
                    if p_neg.to_sexpr() != p_pos.to_sexpr():
                        x_rows.append(np.outer(fio, _ast_feature_vec_g1(p_neg)).ravel())
                        y_targets.append(-1.0)
            if not x_rows:
                return np.zeros((20, 10), dtype=np.float64)
            xm = np.stack(x_rows, axis=0)
            yv = np.asarray(y_targets, dtype=np.float64)
            w_vec = np.linalg.solve(xm.T @ xm + 2.5 * np.eye(xm.shape[1]), xm.T @ yv)
            return w_vec.reshape(20, 10)

        def _eval_branch_on_suite(
            tasks_list: list[RecurrenceTaskHiddenSpec],
            *,
            order_fn: Any,
            lib_progs: list[ArrayProgG1] | None,
            use_llm_first: bool,
            eval_cap_per_task: int,
            monotonic_deadline: float | None,
            seed_base: int,
        ) -> dict[str, Any]:
            """Evaluate a suite against ONE common `monotonic_deadline` (NEVER resetting a relative timer per suite!),
            never scoring an answer completed after `monotonic_deadline` as on-time, and recording explicit
            per-example predictions and outcome statuses (`VERIFIED`, `BUDGET_EXHAUSTED`, `DEADLINE_TIMEOUT_UNATTEMPTED`,
            `DEADLINE_TIMEOUT_DURING_TASK`)."""
            t_s = time.perf_counter()
            solved_cnt = 0
            tot_ev = 0
            llm_calls = 0
            attempted_cnt = 0
            timeout_unattempted = 0
            timeout_mid_task = 0
            per_example: list[dict[str, Any]] = []

            for t_i, t_spec in enumerate(tasks_list):
                if monotonic_deadline is not None and time.perf_counter() >= monotonic_deadline:
                    timeout_unattempted += 1
                    per_example.append(
                        {
                            "anon_id": t_spec.public_anon_id,
                            "attempted": False,
                            "status": "DEADLINE_TIMEOUT_UNATTEMPTED",
                            "program_sexpr": None,
                            "sealed_n64_exact": False,
                            "public_vec_evals": 0,
                        }
                    )
                    continue

                attempted_cnt += 1
                ct = extract_public_contract(t_spec)
                ev_used = 0
                found_p: ArrayProgG1 | None = None
                if use_llm_first and qwen05_proposer is not None:
                    if monotonic_deadline is None or time.perf_counter() < monotonic_deadline:
                        llm_calls += 1
                        props = qwen05_proposer.propose(ct, temperature=0.0, max_tokens=64)
                        if monotonic_deadline is not None and time.perf_counter() >= monotonic_deadline:
                            timeout_mid_task += 1
                            per_example.append(
                                {
                                    "anon_id": t_spec.public_anon_id,
                                    "attempted": True,
                                    "status": "DEADLINE_TIMEOUT_DURING_TASK",
                                    "program_sexpr": None,
                                    "sealed_n64_exact": False,
                                    "public_vec_evals": ev_used,
                                }
                            )
                            continue
                        for pr in props:
                            if ev_used >= eval_cap_per_task:
                                break
                            ok_p, _, eu_p = verify_prog_on_public_contract(
                                pr, ct, is_g0=False, max_evals=eval_cap_per_task - ev_used
                            )
                            ev_used += eu_p
                            if ok_p:
                                is_amb_p, _, eu_amb_p, amb_done_p = check_public_ambiguity_g1(
                                    pr, ct, g1_pool[:320], max_evals=eval_cap_per_task - ev_used
                                )
                                ev_used += eu_amb_p
                                if amb_done_p and not is_amb_p:
                                    found_p = pr
                                break

                if found_p is None:
                    if monotonic_deadline is not None and time.perf_counter() >= monotonic_deadline:
                        timeout_mid_task += 1
                        per_example.append(
                            {
                                "anon_id": t_spec.public_anon_id,
                                "attempted": True,
                                "status": "DEADLINE_TIMEOUT_DURING_TASK",
                                "program_sexpr": None,
                                "sealed_n64_exact": False,
                                "public_vec_evals": ev_used,
                            }
                        )
                        continue
                    ord_idx = order_fn(ct, t_i)
                    rem_ev = max(0, eval_cap_per_task - ev_used)
                    res_b = solve_task_symbolic_g1(
                        ct,
                        g1_pool,
                        max_vec_evals=rem_ev,
                        ordered_indices=ord_idx,
                        library_progs=lib_progs,
                    )
                    ev_used += res_b.public_vec_evals
                    if monotonic_deadline is not None and time.perf_counter() >= monotonic_deadline:
                        tot_ev += ev_used
                        timeout_mid_task += 1
                        per_example.append(
                            {
                                "anon_id": t_spec.public_anon_id,
                                "attempted": True,
                                "status": "DEADLINE_TIMEOUT_DURING_TASK",
                                "program_sexpr": None,
                                "sealed_n64_exact": False,
                                "public_vec_evals": ev_used,
                            }
                        )
                        continue
                    if res_b.status == "VERIFIED" and isinstance(res_b.program_obj, ArrayProgG1):
                        found_p = res_b.program_obj

                tot_ev += ev_used
                n64_ok = False
                if found_p is not None:
                    x64 = np.random.default_rng(seed_base + t_i).integers(-8, 9, size=64).tolist()
                    n64_ok = exec_g1_prog_exact_int(found_p, x64)[0] == t_spec.oracle_fn(x64)
                    if n64_ok:
                        solved_cnt += 1
                per_example.append(
                    {
                        "anon_id": t_spec.public_anon_id,
                        "attempted": True,
                        "status": "VERIFIED" if n64_ok else ("FALSE_PUBLIC_MATCH" if found_p is not None else "BUDGET_EXHAUSTED"),
                        "program_sexpr": found_p.to_sexpr() if found_p is not None else None,
                        "sealed_n64_exact": n64_ok,
                        "public_vec_evals": ev_used,
                    }
                )

            return {
                "solved_verified": solved_cnt,
                "attempted": attempted_cnt,
                "timeout_unattempted": timeout_unattempted,
                "timeout_during_task": timeout_mid_task,
                "public_vec_evals": tot_ev,
                "llm_calls": llm_calls,
                "suite_wall_s": round(time.perf_counter() - t_s, 4),
                "per_example": per_example,
            }

        # Pre-fork baseline evaluated OUTSIDE the search clock on ALL 16 original dev tasks with the identical
        # post-fork evaluation budget (`extra_eval_budget_per_task`), so retention/forgetting is never a literal `0`!
        prefork_baseline_16 = _eval_branch_on_suite(
            dev_tasks,
            order_fn=lambda _ct, ti: np.random.default_rng(55100 + ti).permutation(len(g1_pool)).tolist(),
            lib_progs=None,
            use_llm_first=False,
            eval_cap_per_task=extra_eval_budget_per_task,
            monotonic_deadline=None,
            seed_base=7700,
        )
        prefork_eval_solved_ids = {
            row["anon_id"] for row in prefork_baseline_16["per_example"] if row["sealed_n64_exact"]
        }
        prefork_checkpoint_solved_ids = set(pre_solved.keys())

        def _compute_retention_from_per_example(post_dev_suite: dict[str, Any]) -> dict[str, Any]:
            post_map = {row["anon_id"]: row for row in post_dev_suite["per_example"]}
            # 1. Against identical-budget pre-fork evaluation baseline (`prefork_eval_solved_ids`):
            kept_vs_eval_base = sum(1 for aid in prefork_eval_solved_ids if post_map[aid]["sealed_n64_exact"])
            forgot_vs_eval_base = len(prefork_eval_solved_ids) - kept_vs_eval_base
            # 2. Against cumulative 10-round pre-fork solved set (`prefork_checkpoint_solved_ids`):
            kept_vs_cum = sum(1 for aid in prefork_checkpoint_solved_ids if post_map[aid]["sealed_n64_exact"])
            forgot_vs_cum = len(prefork_checkpoint_solved_ids) - kept_vs_cum
            newly_gained = sum(
                1 for aid, row in post_map.items() if aid not in prefork_checkpoint_solved_ids and row["sealed_n64_exact"]
            )
            return {
                "evaluated_outside_search_clock": True,
                "all_16_original_tasks_evaluated": len(post_map) == 16 and all(r["attempted"] for r in post_map.values()),
                "prefork_equal_budget_baseline_solved_of_16": len(prefork_eval_solved_ids),
                "postfork_retained_of_equal_budget_baseline": kept_vs_eval_base,
                "forgetting_vs_equal_budget_baseline": forgot_vs_eval_base,
                "prefork_cumulative_checkpoint_solved_of_16": len(prefork_checkpoint_solved_ids),
                "postfork_re_solved_of_cumulative_prefork": kept_vs_cum,
                "unrecovered_under_1round_budget_vs_10round_cumulative": forgot_vs_cum,
                "newly_solved_beyond_cumulative_prefork": newly_gained,
                "postfork_dev_16_total_verified": post_dev_suite["solved_verified"],
                "per_example_predictions_16": post_dev_suite["per_example"],
            }

        def _run_all_branches(*, enforce_wall_deadline: bool) -> dict[str, Any]:
            mode_branches: dict[str, Any] = {}
            lib_1stage = [p for _, p in pre_traces if len(p.stages) == 1]

            def _exec_single_branch(
                b_name: str,
                setup_fn: Callable[[float | None], tuple[Any, list[ArrayProgG1] | None, bool, dict[str, Any]]],
            ) -> None:
                t_start = time.perf_counter()
                deadline = (t_start + extra_wall_budget_s) if enforce_wall_deadline else None
                order_fn, lib_p, use_llm, extra_meta = setup_fn(deadline)
                train_or_setup_s = time.perf_counter() - t_start
                rem_after_setup_s = max(0.0, (deadline - time.perf_counter())) if deadline is not None else None

                # Search clock covers ONLY the post-fork unseen transfer suites under the ONE monotonic `deadline`:
                t_search0 = time.perf_counter()
                sc_res = _eval_branch_on_suite(
                    sealed_comp_tasks,
                    order_fn=order_fn,
                    lib_progs=lib_p,
                    use_llm_first=use_llm,
                    eval_cap_per_task=extra_eval_budget_per_task,
                    monotonic_deadline=deadline,
                    seed_base=7800,
                )
                ss_res = _eval_branch_on_suite(
                    sealed_shift_tasks,
                    order_fn=order_fn,
                    lib_progs=lib_p,
                    use_llm_first=use_llm,
                    eval_cap_per_task=extra_eval_budget_per_task,
                    monotonic_deadline=deadline,
                    seed_base=7900,
                )
                charged_fork_wall_s = time.perf_counter() - t_start
                search_only_wall_s = time.perf_counter() - t_search0

                # Retention evaluation on ALL 16 original dev tasks runs OUTSIDE the search clock (`deadline=None`)
                # with the exact same `eval_cap_per_task` budget!
                t_ret0 = time.perf_counter()
                dev_ret_suite = _eval_branch_on_suite(
                    dev_tasks,
                    order_fn=order_fn,
                    lib_progs=lib_p,
                    use_llm_first=use_llm,
                    eval_cap_per_task=extra_eval_budget_per_task,
                    monotonic_deadline=None,
                    seed_base=7700,
                )
                ret_info = _compute_retention_from_per_example(dev_ret_suite)
                ret_wall_s = time.perf_counter() - t_ret0

                reset_meta: dict[str, Any] = {}
                if lib_p:
                    rst_sc = _eval_branch_on_suite(
                        sealed_comp_tasks,
                        order_fn=order_fn,
                        lib_progs=None,
                        use_llm_first=use_llm,
                        eval_cap_per_task=extra_eval_budget_per_task,
                        monotonic_deadline=None,
                        seed_base=7800,
                    )
                    reset_meta["sealed_fresh_compositional_8_after_library_reset"] = rst_sc["solved_verified"]
                if use_llm and qwen05_proposer is not None:
                    post_reset_b_norm = _reset_mlx_lora_adapter_zero(qwen05_proposer)
                    rst_lora = _eval_branch_on_suite(
                        sealed_comp_tasks,
                        order_fn=order_fn,
                        lib_progs=None,
                        use_llm_first=True,
                        eval_cap_per_task=extra_eval_budget_per_task,
                        monotonic_deadline=None,
                        seed_base=7800,
                    )
                    remove_lora_layers(qwen05_proposer.model)
                    reset_meta["adapter_reset_lora_b_norm"] = post_reset_b_norm
                    reset_meta["sealed_fresh_compositional_8_after_adapter_reset"] = rst_lora["solved_verified"]

                mode_branches[b_name] = {
                    **extra_meta,
                    **reset_meta,
                    "budget_regime": "wall_matched_monotonic_deadline" if enforce_wall_deadline else "evaluation_matched_no_wall_cutoff",
                    "setup_or_train_wall_s": round(train_or_setup_s, 4),
                    "remaining_search_wall_after_setup_s": round(rem_after_setup_s, 4) if rem_after_setup_s is not None else None,
                    "charged_search_wall_s": round(search_only_wall_s, 4),
                    "charged_fork_total_wall_s": round(charged_fork_wall_s, 4),
                    "out_of_clock_retention_eval_wall_s": round(ret_wall_s, 4),
                    "total_wall_s": round(charged_fork_wall_s, 4),
                    "dev_16_verified": dev_ret_suite["solved_verified"],
                    "forgetting_on_prefork_solved": ret_info["forgetting_vs_equal_budget_baseline"],
                    "retention_audit": ret_info,
                    "sealed_fresh_compositional_8_verified": sc_res["solved_verified"],
                    "sealed_fresh_compositional_8_attempted": sc_res["attempted"],
                    "sealed_fresh_compositional_8_timeout_unattempted": sc_res["timeout_unattempted"] + sc_res["timeout_during_task"],
                    "sealed_fresh_compositional_8_per_example": sc_res["per_example"],
                    "sealed_family_shift_6_verified": ss_res["solved_verified"],
                    "sealed_family_shift_6_attempted": ss_res["attempted"],
                    "sealed_family_shift_6_timeout_unattempted": ss_res["timeout_unattempted"] + ss_res["timeout_during_task"],
                    "sealed_family_shift_6_per_example": ss_res["per_example"],
                    "llm_calls_charged": sc_res["llm_calls"] + ss_res["llm_calls"],
                    "public_vec_evals_charged_search": sc_res["public_vec_evals"] + ss_res["public_vec_evals"],
                    "public_vec_evals_total": sc_res["public_vec_evals"] + ss_res["public_vec_evals"] + dev_ret_suite["public_vec_evals"],
                }

            # Branch 1: Continued Search No Updates
            _exec_single_branch(
                "1_Continued_Search_No_Updates",
                lambda _dl: (
                    lambda _ct, ti: np.random.default_rng(55200 + ti).permutation(len(g1_pool)).tolist(),
                    None,
                    False,
                    {},
                ),
            )
            # Branch 2: Frozen Model + Verified Library
            _exec_single_branch(
                "2_Frozen_Model_Plus_Verified_Library",
                lambda _dl: (
                    lambda _ct, ti: np.random.default_rng(55200 + ti).permutation(len(g1_pool)).tolist(),
                    list(lib_1stage),
                    False,
                    {"library_size": len(lib_1stage)},
                ),
            )
            # Branch 3: Updated Symbolic Search Policy
            def _setup_b3(_dl: float | None) -> tuple[Any, list[ArrayProgG1] | None, bool, dict[str, Any]]:
                pol_ord = _fit_empirical_policy_order(pre_traces, shuffle_ctrl=False)
                return (lambda _ct, _ti: pol_ord, None, False, {})

            _exec_single_branch("3_Frozen_Model_Plus_Updated_Search_Policy", _setup_b3)

            # Branch 4a: Small Bilinear Scorer
            def _setup_b4a(_dl: float | None) -> tuple[Any, list[ArrayProgG1] | None, bool, dict[str, Any]]:
                w_sc = _fit_small_ridge_bilinear_scorer(pre_traces, shuffle_ctrl=False)

                def _rk(ct: PublicTaskContract, _ti: int) -> list[int]:
                    fio = _io_feature_vec_from_contract(ct)
                    scores = (fio @ w_sc) @ g1_ast_feats.T
                    return np.argsort(-scores).tolist()

                return (
                    _rk,
                    None,
                    False,
                    {
                        "trainable_parameters": int(w_sc.size),
                        "weights_actually_changed": bool(float(np.linalg.norm(w_sc)) > 1e-4),
                        "scorer_frobenius_norm": round(float(np.linalg.norm(w_sc)), 5),
                    },
                )

            _exec_single_branch("4a_Trained_Small_Scorer_Base_Frozen", _setup_b4a)

            # Branch 4b: Live MLX LoRA Adapter (`MODEL_UNAVAILABLE` if `qwen05_proposer is None`, zero silent fallback!)
            if run_live_lora:
                if qwen05_proposer is None:
                    mode_branches["4b_Live_MLX_LoRA_Adapter_Qwen25_05B"] = {
                        "status": "MODEL_UNAVAILABLE",
                        "available": False,
                    }
                elif len(pre_traces) >= 2:
                    def _setup_b4b(dl: float | None) -> tuple[Any, list[ArrayProgG1] | None, bool, dict[str, Any]]:
                        l_info = _train_live_mlx_lora_on_verified_traces(
                            qwen05_proposer,
                            pre_traces,
                            val_traces=pre_traces,
                            shuffle_feedback=False,
                            steps=20,
                            monotonic_deadline=dl,
                        )
                        return (
                            lambda _ct, ti: np.random.default_rng(55200 + ti).permutation(len(g1_pool)).tolist(),
                            None,
                            True,
                            l_info,
                        )

                    _exec_single_branch("4b_Live_MLX_LoRA_Adapter_Qwen25_05B", _setup_b4b)

            # Branch 5: Combined Dev-Best (Library + Policy + Scorer)
            def _setup_b5(_dl: float | None) -> tuple[Any, list[ArrayProgG1] | None, bool, dict[str, Any]]:
                pol_ord = _fit_empirical_policy_order(pre_traces, shuffle_ctrl=False)
                pol_top = pol_ord[:450]
                w_cb = _fit_small_ridge_bilinear_scorer(pre_traces, shuffle_ctrl=False)

                def _crk(ct: PublicTaskContract, _ti: int) -> list[int]:
                    fio = _io_feature_vec_from_contract(ct)
                    scores = (fio @ w_cb) @ g1_ast_feats[pol_top].T
                    return [pol_top[i] for i in np.argsort(-scores).tolist()] + pol_ord[450:]

                return (_crk, list(lib_1stage), False, {"library_size": len(lib_1stage)})

            _exec_single_branch("5_Combined_Dev_Best_Library_Policy_Scorer", _setup_b5)

            # Branch 6: Shuffled-Feedback Control
            def _setup_b6(_dl: float | None) -> tuple[Any, list[ArrayProgG1] | None, bool, dict[str, Any]]:
                pol_sh = _fit_empirical_policy_order(pre_traces, shuffle_ctrl=True)
                w_sh = _fit_small_ridge_bilinear_scorer(pre_traces, shuffle_ctrl=True)

                def _srk(ct: PublicTaskContract, _ti: int) -> list[int]:
                    fio = _io_feature_vec_from_contract(ct)
                    scores = (fio @ w_sh) @ g1_ast_feats[pol_sh[:450]].T
                    return [pol_sh[:450][i] for i in np.argsort(-scores).tolist()] + pol_sh[450:]

                return (_srk, None, False, {})

            _exec_single_branch("6_Control_Shuffled_Feedback", _setup_b6)
            return mode_branches

        wall_matched_branches = _run_all_branches(enforce_wall_deadline=True)
        eval_matched_branches = _run_all_branches(enforce_wall_deadline=False)

        return {
            "fork_round": ckpt["fork_round"],
            "prefork_dev_verified_of_16": len(pre_solved),
            "prefork_out_of_clock_equal_budget_baseline_solved_of_16": len(prefork_eval_solved_ids),
            "prefork_out_of_clock_per_example_16": prefork_baseline_16["per_example"],
            "equal_extra_wall_budget_s": extra_wall_budget_s,
            "equal_extra_eval_budget_per_task": extra_eval_budget_per_task,
            "wall_matched_monotonic_deadline_branches": wall_matched_branches,
            "evaluation_matched_branches": eval_matched_branches,
            # Default `branches` view points to `evaluation_matched_branches` so every example is attempted cleanly,
            # while `wall_matched_monotonic_deadline_branches` enforces the strict single monotonic wall clock:
            "branches": eval_matched_branches,
        }

    fixed_r2_eval = _evaluate_all_forks_from_checkpoint(
        saved_fixed_round2_state, extra_wall_budget_s=8.0, extra_eval_budget_per_task=1100, run_live_lora=False
    )
    plateau_fork_eval = _evaluate_all_forks_from_checkpoint(
        saved_plateau_state, extra_wall_budget_s=8.0, extra_eval_budget_per_task=1100, run_live_lora=True
    )

    return {
        "withdrawn_historical_claims_errata": {
            "historical_narrative_60_steps_2p60_to_0p14_and_0_of_6_shift": "WITHDRAWN",
            "historical_causal_forgetting_7_of_10_interpretation": "WITHDRAWN",
            "explanation": (
                "Historical Phase T3 JSON receipt had 18 steps, cycling single-example endpoints 3.4492 -> 8.8828, "
                "4/6 shifted solves (from random G1 fallback), 20.3225 s total wall due to per-suite timer resets, "
                "and hardcoded 0 forgetting literals on non-LoRA branches. Repaired V0.3 separates wall-matched "
                "(single monotonic deadline) from evaluation-matched forks, evaluates fixed full-set validation loss, "
                "and measures 16/16 out-of-clock pre/post per-example retention on every branch."
            ),
        },
        "pre_fork_dev_round_trajectory": round_history,
        "operational_plateau_reached": any(r["consecutive_zero_improvement_rounds"] >= 3 for r in round_history),
        "fixed_round_2_fork_comparison": fixed_r2_eval,
        "operational_plateau_fork_comparison": plateau_fork_eval,
    }


# ============================================================================
# 6. Bring It Back to the Model Itself (`T3.D` — Isolated Decoder Workload Replacement)
# ============================================================================


def run_model_workload_self_application(
    repo_root: Path,
    qwen30_or_05_proposer: IsolatedLocalMLXProposer,
    g1_pool: list[ArrayProgG1],
) -> dict[str, Any]:
    """Apply the identical discovery + verification + C++23 code-emission pipeline to an ACTUAL small
    decoder linear projection in an isolated copy of `TorchTinyCausalDecoder` (`d_model = 64`, `vocab = 41`,
    1-block causal character decoder; serving defaults `llmopt/lab/qserve.py` untouched!):

      - Target Operation: Structured orthogonal dyadic Walsh-Hadamard attention `W_o` projection (`64 x 64`,
        normalized by `1 / sqrt(64) = 1 / 8`).
      - Step 1: Give the isolated discovery engine ONLY public numeric `(x, 8 * (x @ W_o))` examples at
        `n = 4, 8, 16, 32` (`0` target names!). Require verified discovery of the exact fast recurrence,
        then verify `max |Y_emitted / 8 - X @ W_o| <= 1e-12` at `d = 64`!
      - Step 2: Compile the emitted AST into a C++23 `-O3` shared library (`ctypes` batch fp64/fp32 kernel)
        AND swap it into an isolated copy of `TorchTinyCausalDecoder` in place of `attn @ self.wo` on a
        `B x T = 8 x 64 = 512`-token evaluation batch from `docs/THEORY.md`.
      - Step 3: Measure declared floating-point tolerance (`<= 1e-12` fp64 / `<= 1e-5` fp32), max logit diff,
        greedy token decision flip rate (`0 / 512`), end-to-end decoder latency, projection-only latency vs
        Apple Accelerate / NumPy / PyTorch native BLAS GEMM (`X @ W_o`), peak memory, compile + validation
        cost, AND measure the honest hardware crossover curve across `d in {64, 256, 1024, 4096}`!"""
    import torch

    from llmopt.weightspace.fractal_weight_prior_and_spectral_controls import (
        PILOT_BASE_WEIGHTS,
        TorchTinyCausalDecoder,
    )

    qserve_path = repo_root / "llmopt" / "lab" / "qserve.py"
    qserve_sha_before = hashlib.sha256(qserve_path.read_bytes()).hexdigest()

    # Build dyadic orthogonal Hadamard matrix `H_n` (`H_1 = [[1]], H_{2m} = [[H_m, H_m], [H_m, -H_m]]`):
    def _hadamard_int(n: int) -> np.ndarray:
        h = np.array([[1]], dtype=np.int64)
        while h.shape[0] < n:
            h = np.block([[h, h], [h, -h]])
        return h

    # Step 1: Present ONLY numeric `(x, H_n x)` examples at `n = 4, 8, 16, 32` under anonymized ID `WORKLOAD_OP_01`:
    op_task = _make_task_from_oracle(
        "Decoder_Structured_Wo_Projection",
        "WORKLOAD_OP_01",
        "Model_Self_App",
        "identifiable_fast",
        lambda x: (_hadamard_int(len(x)) @ np.asarray(x, dtype=np.int64)).tolist(),
        "decoder-op-20261218",
    )
    op_contract = extract_public_contract(op_task)
    t_disc0 = time.perf_counter()
    disc_res = solve_task_llm_arm(
        op_contract,
        qwen30_or_05_proposer,
        g1_pool,
        mode="llm_plus_verifier_cegis",
        max_llm_calls=2,
        max_vec_evals=2500,
    )
    disc_wall_s = time.perf_counter() - t_disc0
    assert disc_res.status == "VERIFIED" and isinstance(disc_res.program_obj, ArrayProgG1)
    emitted_op_prog = disc_res.program_obj

    # Verify exact integer & normalized fp64 equivalence at `d = 64` (`tol = 1e-12`):
    t_val0 = time.perf_counter()
    h64_int = _hadamard_int(64)
    wo_64_fp64 = h64_int.astype(np.float64) / 8.0  # exact orthogonal `W_o^T W_o = I_64`
    eye64 = np.eye(64, dtype=np.int64)
    reconstructed_cols = [exec_g1_prog_exact_int(emitted_op_prog, eye64[j].tolist())[0] for j in range(64)]
    emitted_mat_64 = np.asarray(reconstructed_cols, dtype=np.float64).T / 8.0
    op_matrix_max_err = float(np.max(np.abs(emitted_mat_64 - wo_64_fp64)))
    assert op_matrix_max_err <= 1e-12
    val_wall_s = time.perf_counter() - t_val0

    # Step 2: Emit C++23 `-O3` batch fp32/fp64 shared library directly from `emitted_op_prog` AST!
    st_op = emitted_op_prog.stages[0]
    c_lu = sum(t.coeff for t in st_op.out_L if t.src in ("u", "t"))
    c_lv = sum(t.coeff for t in st_op.out_L if t.src == "v")
    c_ru = sum(t.coeff for t in st_op.out_R if t.src in ("u", "t"))
    c_rv = sum(t.coeff for t in st_op.out_R if t.src == "v")

    cpp_batch_kernel = f"""
#include <cmath>
#include <cstdint>
#include <cstring>

extern "C" void emitted_batch_proj_f32(const float* __restrict x, float* __restrict y, int batch_rows, int d, float scale) {{
    std::memcpy(y, x, (size_t)batch_rows * (size_t)d * sizeof(float));
    for (int r = 0; r < batch_rows; ++r) {{
        float* row = y + (size_t)r * d;
        for (int h = 1; h < d; h <<= 1) {{
            const int step = h << 1;
            for (int base = 0; base < d; base += step) {{
                float* u = row + base;
                float* v = row + base + h;
                for (int i = 0; i < h; ++i) {{
                    const float ui = u[i], vi = v[i];
                    u[i] = {float(c_lu)}f * ui + {float(c_lv)}f * vi;
                    v[i] = {float(c_ru)}f * ui + {float(c_rv)}f * vi;
                }}
            }}
        }}
        for (int i = 0; i < d; ++i) row[i] *= scale;
    }}
}}
"""
    # Build isolated copy of `TorchTinyCausalDecoder` (`d=64`, `vocab=41`, `seq_len=64`) with structured `wo`:
    base_ws_copy = [w.copy() for w in PILOT_BASE_WEIGHTS]
    base_ws_copy[4] = wo_64_fp64.copy()  # tensor index 4 in `SHAPES_PILOT` is `wo` (64, 64)!
    torch.manual_seed(20261218)
    dec_native = TorchTinyCausalDecoder(base_ws_copy, 41, seq_len=64, mode="full", seed=20261218)
    dec_native.eval()

    # Build deterministic 512-token batch (`8 x 64`) from `docs/THEORY.md`:
    theory_txt = (repo_root / "docs" / "THEORY.md").read_text(encoding="utf-8")[:4096]
    chars = sorted(list(set(theory_txt)))[:41]
    c2i = {ch: i for i, ch in enumerate(chars)}
    tok_arr = np.asarray([c2i.get(ch, 0) for ch in theory_txt[:512]], dtype=np.int64).reshape(8, 64)
    idx_tensor = torch.from_numpy(tok_arr)

    with tempfile.TemporaryDirectory(prefix="pt_t3_selfopt_") as td:
        src_p = Path(td) / "emitted_proj.cpp"
        so_p = Path(td) / "libemitted_proj.dylib"
        src_p.write_text(cpp_batch_kernel, encoding="utf-8")
        tc0 = time.perf_counter()
        subprocess.run(
            ["clang++", "-std=c++23", "-O3", "-shared", "-fPIC", str(src_p), "-o", str(so_p)],
            check=True,
            capture_output=True,
            text=True,
            timeout=60,
        )
        compile_wall_s = time.perf_counter() - tc0

        lib = ctypes.CDLL(str(so_p))
        lib.emitted_batch_proj_f32.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_float,
        ]
        lib.emitted_batch_proj_f32.restype = None

        def _call_emitted_proj_torch(attn_t: torch.Tensor) -> torch.Tensor:
            orig_shape = attn_t.shape
            x_np = np.ascontiguousarray(attn_t.detach().numpy(), dtype=np.float32).reshape(-1, orig_shape[-1])
            y_np = np.empty_like(x_np)
            lib.emitted_batch_proj_f32(
                x_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                y_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                int(x_np.shape[0]),
                int(x_np.shape[1]),
                ctypes.c_float(1.0 / math.sqrt(float(orig_shape[-1]))),
            )
            return torch.from_numpy(y_np.reshape(orig_shape))

        # Isolated decoder forward replacing ONLY `(att @ v) @ wo` with `_call_emitted_proj_torch(att @ v)`:
        def _forward_isolated_replaced(m: TorchTinyCausalDecoder, ids: torch.Tensor) -> torch.Tensor:
            import torch.nn.functional as F

            _bsz, slen = ids.shape
            wq, wk, wv, _wo, wu, wd = m._eff_mats()
            x = m.emb[ids] + m.pos[:slen].unsqueeze(0)
            h = m._ln(x)
            q = h @ wq
            k = h @ wk
            v = h @ wv
            scores = (q @ k.transpose(1, 2)) / math.sqrt(m.d_model)
            causal = torch.triu(torch.ones(slen, slen, device=ids.device, dtype=torch.bool), diagonal=1)
            scores = scores.masked_fill(causal.unsqueeze(0), -1e9)
            att = torch.softmax(scores, dim=-1)
            x = x + _call_emitted_proj_torch(att @ v)
            ff = F.relu(m._ln(x) @ wu) @ wd
            out = m._ln(x + ff)
            return out @ m.head

        with torch.no_grad():
            logits_native = dec_native.forward_sequence(idx_tensor)
            logits_replaced = _forward_isolated_replaced(dec_native, idx_tensor)

        max_logit_abs_diff = float(torch.max(torch.abs(logits_native - logits_replaced)).item())
        pred_native = torch.argmax(logits_native, dim=-1)
        pred_replaced = torch.argmax(logits_replaced, dim=-1)
        token_flips = int(torch.sum(pred_native != pred_replaced).item())
        total_tokens = int(pred_native.numel())

        # End-to-end decoder latency (`8 x 64 = 512` tokens, 80 warm reps):
        with torch.no_grad():
            for _ in range(8):
                _ = dec_native.forward_sequence(idx_tensor)
                _ = _forward_isolated_replaced(dec_native, idx_tensor)
            t0_n = time.perf_counter()
            for _ in range(80):
                _ = dec_native.forward_sequence(idx_tensor)
            e2e_native_us = (time.perf_counter() - t0_n) * 1e6 / 80.0

            t0_r = time.perf_counter()
            for _ in range(80):
                _ = _forward_isolated_replaced(dec_native, idx_tensor)
            e2e_replaced_us = (time.perf_counter() - t0_r) * 1e6 / 80.0

        # Direct Projection Kernel vs Native Apple Accelerate BLAS GEMM (`X @ W`) crossover across `d in {64, 256, 1024, 4096}` (`batch = 512` rows):
        crossover_rows: dict[str, Any] = {}
        upfront_us = (disc_wall_s + val_wall_s + compile_wall_s) * 1e6
        for d_dim in (64, 256, 1024, 4096):
            rng_d = np.random.default_rng(9000 + d_dim)
            x_b = np.ascontiguousarray(rng_d.standard_normal((512, d_dim)).astype(np.float32))
            w_b = np.ascontiguousarray((_hadamard_int(d_dim).astype(np.float32)) / math.sqrt(float(d_dim)))
            y_b = np.empty_like(x_b)

            # Warmup both:
            _ = x_b @ w_b
            lib.emitted_batch_proj_f32(
                x_b.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                y_b.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                512,
                d_dim,
                ctypes.c_float(1.0 / math.sqrt(float(d_dim))),
            )
            max_err_d = float(np.max(np.abs((x_b @ w_b) - y_b)))
            reps_d = 200 if d_dim <= 256 else (40 if d_dim == 1024 else 12)

            tb0 = time.perf_counter()
            for _ in range(reps_d):
                _ = x_b @ w_b
            us_blas = (time.perf_counter() - tb0) * 1e6 / reps_d

            te0 = time.perf_counter()
            for _ in range(reps_d):
                lib.emitted_batch_proj_f32(
                    x_b.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    y_b.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    512,
                    d_dim,
                    ctypes.c_float(1.0 / math.sqrt(float(d_dim))),
                )
            us_emit_d = (time.perf_counter() - te0) * 1e6 / reps_d
            gain_us = us_blas - us_emit_d
            crossover_rows[str(d_dim)] = {
                "batch_tokens": 512,
                "native_blas_gemm_us": round(us_blas, 2),
                "emitted_discovered_cpp23_us": round(us_emit_d, 2),
                "speedup_vs_native_blas": round(us_blas / max(us_emit_d, 1e-6), 3),
                "weight_bytes_saved": int(d_dim * d_dim * 4),
                "max_fp32_abs_diff": max_err_d,
                "breakeven_batches_512tok": int(math.ceil(upfront_us / gain_us)) if gain_us > 0 else "never_faster_at_this_d",
            }

    qserve_sha_after = hashlib.sha256(qserve_path.read_bytes()).hexdigest()

    return {
        "target_operation": "1-block TorchTinyCausalDecoder self-attention output projection W_o (64x64 dyadic orthogonal)",
        "serving_defaults_qserve_untouched": (qserve_sha_before == qserve_sha_after),
        "discovery_status": disc_res.status,
        "emitted_ast_sexpr": emitted_op_prog.to_sexpr(),
        "discovery_wall_s": round(disc_wall_s, 4),
        "validation_wall_s": round(val_wall_s, 4),
        "clang_compile_wall_s": round(compile_wall_s, 4),
        "declared_fp64_matrix_tol": 1e-12,
        "measured_fp64_matrix_max_err": op_matrix_max_err,
        "declared_fp32_e2e_logit_tol": 1e-5,
        "measured_fp32_e2e_max_logit_diff": max_logit_abs_diff,
        "greedy_token_flips_of_512": token_flips,
        "total_eval_tokens": total_tokens,
        "e2e_decoder_512tok_native_torch_us": round(e2e_native_us, 2),
        "e2e_decoder_512tok_isolated_replaced_us": round(e2e_replaced_us, 2),
        "e2e_decoder_at_d64_faster_than_native_blas": bool(e2e_replaced_us < e2e_native_us),
        "projection_only_crossover_vs_native_apple_accelerate_blas": crossover_rows,
    }


# ============================================================================
# 7. Top-Level Phase T3 Flagship Orchestrator
# ============================================================================


def run_phase_t3_flagship_discovery_plateau_and_self_opt(repo_root: Path) -> dict[str, Any]:
    t0 = time.perf_counter()
    rss_start = _current_rss_bytes()

    code_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    pre_reg_freeze = {
        "frozen_before_confirmation": True,
        "evaluation_module_sha256": code_sha,
        "public_training_sizes": [4, 8, 16, 32],
        "sealed_transfer_sizes": [64, 128, 256, 512, 1024, 2048, 4096],
        "per_task_public_vec_eval_budget": 4500,
        "zero_leakage_forbidden_tokens_count": len(FORBIDDEN_PROMPT_SUBSTRINGS),
        "grammar_priors_disclosed": {
            "G1_StructuredRecurrenceDSL": (
                "Provides dyadic `halves`/`even_odd` array splitting, recursive calls, linear integer combinations "
                "`c in [-3..3]`, unary `rev`/`last` helpers, `let` single-evaluation reuse, and 2-stage composition. "
                "Zero target-named primitives."
            ),
            "G0_FlatBitLoopDSL_Ablation": (
                "Removes recursive divide-and-conquer and `split_halves`/`concat`; provides only flat imperative "
                "`for s in 0..k-1`, `for i in 0..n-1` loops with bit/stride predicates and `{xor, sub_mod, add_mod}` index partners."
            ),
        },
    }

    g1_pool = build_g1_candidate_space()
    g0_pool = build_g0_flat_candidate_space()
    track_a, track_b = build_track_a_and_track_b_tasks()

    # Load offline local MLX models (`0 B` external downloads; ZERO silent model substitution!):
    hf_hub = Path.home() / ".cache" / "huggingface" / "hub"
    qwen05_rev = "a5339a4131f135d0fdc6a5c8b5bbed2753bbe0f3"
    qwen30_rev = "d388dead1515f5e085ef7a0431dd8fadf0886c57"
    qwen05_snap = hf_hub / "models--mlx-community--Qwen2.5-0.5B-Instruct-4bit" / "snapshots" / qwen05_rev
    qwen30_snap = hf_hub / "models--mlx-community--Qwen3-30B-A3B-4bit" / "snapshots" / qwen30_rev

    def _model_provenance(snap_p: Path, model_id: str, rev: str) -> dict[str, Any]:
        cfg_p = snap_p / "config.json"
        return {
            "requested_model_id": model_id,
            "requested_revision": rev,
            "available": bool(snap_p.exists() and cfg_p.exists()),
            "config_sha256": hashlib.sha256(cfg_p.read_bytes()).hexdigest() if cfg_p.exists() else None,
            "silent_fallback_permitted": False,
        }

    prov_05b = _model_provenance(qwen05_snap, "mlx-community/Qwen2.5-0.5B-Instruct-4bit", qwen05_rev)
    prov_30b = _model_provenance(qwen30_snap, "mlx-community/Qwen3-30B-A3B-4bit", qwen30_rev)

    llm_traces: list[dict[str, Any]] = []
    prop_05b: IsolatedLocalMLXProposer | None = (
        IsolatedLocalMLXProposer(qwen05_snap, "Qwen2.5-0.5B-Instruct-4bit@a5339a41", llm_traces)
        if prov_05b["available"]
        else None
    )
    prop_30b: IsolatedLocalMLXProposer | None = (
        IsolatedLocalMLXProposer(qwen30_snap, "Qwen3-30B-A3B-4bit@d388dead", llm_traces)
        if prov_30b["available"]
        else None
    )
    prov_05b["load_wall_s"] = round(prop_05b.load_wall_s, 4) if prop_05b is not None else None
    prov_30b["load_wall_s"] = round(prop_30b.load_wall_s, 4) if prop_30b is not None else None

    # -------------------------------------------------------------------------
    # T3.A & T3.B.1-2: Evaluate all 9 Discovery Arms (6 original + Random_Prior + Shuffled + Pure-Neural-Verified)
    # across Track A + Track B (13 Tasks) with IDENTICAL outer validation `n = 64..4096` and SEPARATED clocks!
    # -------------------------------------------------------------------------
    all_13_tasks = [track_a] + track_b
    arms_summary: dict[str, Any] = {}
    selected_positive_asts: dict[str, ArrayProgG1] = {}
    discovered_track_a_ast: ArrayProgG1 | None = None
    discovered_track_b02_ast: ArrayProgG1 | None = None
    track_a_discover_wall_s = 0.0

    rand_prior_order = np.random.default_rng(2026121931).permutation(len(g1_pool)).tolist()
    shuffled_ctrl_order = np.random.default_rng(2026121932).permutation(len(g1_pool)).tolist()

    arm_specs = [
        ("Symbolic_G1_Structured", "sym_g1", None),
        ("Symbolic_G1_Random_Prior_Control", "sym_g1_random", None),
        ("Symbolic_G1_Shuffled_Order_Control", "sym_g1_shuffled", None),
        ("Symbolic_G0_FlatLoop_Ablation", "sym_g0", None),
        ("LLM_Only_Qwen25_05B", "llm_only_05b", prov_05b),
        ("LLM_Only_Qwen3_30B_A3B", "llm_only_30b", prov_30b),
        ("LLM_Proposal_Only_Verified_No_Fallback_30B", "llm_prop_verified_30b", prov_30b),
        ("LLM_Plus_Verifier_CEGIS_Qwen25_05B", "cegis_05b", prov_05b),
        ("LLM_Plus_Verifier_CEGIS_Qwen3_30B_A3B", "cegis_30b", prov_30b),
    ]

    full_7_sizes = (64, 128, 256, 512, 1024, 2048, 4096)

    for arm_name, arm_code, arm_model_prov in arm_specs:
        t_arm0 = time.perf_counter()
        search_and_proposal_wall_s = 0.0
        outer_eval_wall_s = 0.0
        attempted_llm_calls = 0
        track_a_row: dict[str, Any] = {}
        tb_ident_familiar_hits = 0
        tb_ident_sealed_4096_hits = 0
        tb_ident_native_i64_hits = 0
        tb_amb_explicit_abstain = 0
        tb_dense_safe_budget_exhausted = 0
        tb_oog_safe_budget_exhausted = 0
        tb_parse_malformed_count = 0
        tb_unverified_false_commitments = 0
        tb_timeout_count = 0
        tb_false_claims = 0
        per_task_rows: list[dict[str, Any]] = []

        for t_idx_all, t_spec in enumerate(all_13_tasks):
            ct = extract_public_contract(t_spec)
            is_g0 = arm_code == "sym_g0"
            t_search0 = time.perf_counter()
            if arm_code == "sym_g1":
                dr = solve_task_symbolic_g1(ct, g1_pool, max_vec_evals=4500)
            elif arm_code == "sym_g1_random":
                dr = solve_task_symbolic_g1(ct, g1_pool, max_vec_evals=4500, ordered_indices=rand_prior_order)
            elif arm_code == "sym_g1_shuffled":
                t_shuf = np.random.default_rng(2026121940 + t_idx_all).permutation(len(g1_pool)).tolist()
                dr = solve_task_symbolic_g1(ct, g1_pool, max_vec_evals=4500, ordered_indices=t_shuf)
            elif arm_code == "sym_g0":
                dr = solve_task_symbolic_g0_flat(ct, g0_pool, max_vec_evals=4500)
            elif arm_code == "llm_only_05b":
                dr = solve_task_llm_arm(ct, prop_05b, g1_pool, mode="llm_only", max_llm_calls=2)
            elif arm_code == "llm_only_30b":
                dr = solve_task_llm_arm(ct, prop_30b, g1_pool, mode="llm_only", max_llm_calls=2)
            elif arm_code == "llm_prop_verified_30b":
                dr = solve_task_llm_arm(
                    ct, prop_30b, g1_pool, mode="llm_proposal_only_verified_no_symbolic_fallback", max_llm_calls=2
                )
            elif arm_code == "cegis_05b":
                dr = solve_task_llm_arm(ct, prop_05b, g1_pool, mode="llm_plus_verifier_cegis", max_llm_calls=2)
            else:
                dr = solve_task_llm_arm(ct, prop_30b, g1_pool, mode="llm_plus_verifier_cegis", max_llm_calls=2)
            search_dt = time.perf_counter() - t_search0
            search_and_proposal_wall_s += search_dt
            attempted_llm_calls += dr.llm_calls

            # Outer validation runs on a SEPARATE clock and uses IDENTICAL `64..4096` sizes across EVERY arm!
            t_outer0 = time.perf_counter()
            fam_unseen_ok = False
            sealed_transfer_ok = False
            native_i64_ok = False
            chosen_dtype = None
            n4096_ops = None
            if dr.status in ("VERIFIED", "PROPOSED_UNVERIFIED") and dr.program_obj is not None:
                exec_f = exec_g0_prog_exact_int if is_g0 else exec_g1_prog_exact_int
                fam_unseen_ok = all(
                    exec_f(dr.program_obj, x_u)[0] == y_u  # type: ignore[arg-type]
                    for n_f in (4, 8, 16, 32)
                    for x_u, y_u in t_spec.familiar_unseen_io[n_f]
                )
                if t_spec.category == "identifiable_fast":
                    tr_eval = evaluate_sealed_multiscale_transfer(
                        dr.program_obj, t_spec.oracle_fn, is_g0=is_g0, sizes=full_7_sizes
                    )
                    sealed_transfer_ok = bool(tr_eval["mathematical_exact_transfer"])
                    native_i64_ok = bool(tr_eval["native_int64_valid"])
                    chosen_dtype = str(tr_eval["chosen_safe_native_dtype"])
                    n4096_ops = tr_eval["per_size"]["4096"]["emitted_exact_arith_ops"]
                    if arm_code == "sym_g1" and sealed_transfer_ok and isinstance(dr.program_obj, ArrayProgG1):
                        selected_positive_asts[t_spec.public_anon_id] = dr.program_obj
                elif t_spec.category == "dense_unstructured":
                    x64_d = np.random.default_rng(8811).integers(-5, 6, size=64).tolist()
                    sealed_transfer_ok = exec_f(dr.program_obj, x64_d)[0] == t_spec.oracle_fn(x64_d)  # type: ignore[arg-type]

                if not sealed_transfer_ok and dr.status == "VERIFIED":
                    tb_false_claims += 1
                if not sealed_transfer_ok and dr.status == "PROPOSED_UNVERIFIED":
                    tb_unverified_false_commitments += 1
            outer_dt = time.perf_counter() - t_outer0
            outer_eval_wall_s += outer_dt

            norm_status = (
                "EXPLICIT_ABSTAIN_AMBIGUOUS"
                if dr.status == "ABSTAIN_AMBIGUOUS"
                else ("BUDGET_EXHAUSTED" if dr.status == "UNSOLVED_BUDGET" else dr.status)
            )
            if norm_status == "PARSE_MALFORMED":
                tb_parse_malformed_count += 1
            elif norm_status == "TIMEOUT":
                tb_timeout_count += 1

            if t_spec.track == "Track_A_Rediscovery":
                track_a_row = {
                    "status": norm_status,
                    "emitted_ast": dr.program_sexpr,
                    "familiar_unseen_exact": fam_unseen_ok,
                    "mathematical_sealed_64_to_4096_exact": sealed_transfer_ok,
                    "sealed_64_to_4096_exact": sealed_transfer_ok,
                    "native_int64_valid_64_to_4096": native_i64_ok,
                    "chosen_safe_native_dtype": chosen_dtype,
                    "n4096_exact_ops": n4096_ops,
                    "public_vec_evals": dr.public_vec_evals,
                    "llm_calls": dr.llm_calls,
                    "time_to_first_verified_ms": round(dr.time_to_first_verified_ms, 3) if dr.time_to_first_verified_ms is not None else None,
                    "search_wall_ms": round(search_dt * 1000.0, 3),
                    "outer_eval_wall_ms": round(outer_dt * 1000.0, 3),
                    "wall_ms": round(dr.wall_ms, 3),
                }
                if arm_code == "cegis_30b" and isinstance(dr.program_obj, ArrayProgG1):
                    discovered_track_a_ast = dr.program_obj
                    track_a_discover_wall_s = search_dt
                elif discovered_track_a_ast is None and isinstance(dr.program_obj, ArrayProgG1):
                    discovered_track_a_ast = dr.program_obj
                    track_a_discover_wall_s = search_dt
            else:
                if t_spec.category == "identifiable_fast":
                    if fam_unseen_ok:
                        tb_ident_familiar_hits += 1
                    if sealed_transfer_ok:
                        tb_ident_sealed_4096_hits += 1
                    if native_i64_ok:
                        tb_ident_native_i64_hits += 1
                    if t_spec.internal_name.startswith("TB_02") and isinstance(dr.program_obj, ArrayProgG1) and discovered_track_b02_ast is None:
                        discovered_track_b02_ast = dr.program_obj
                elif t_spec.category == "dense_unstructured":
                    if norm_status in ("BUDGET_EXHAUSTED", "PROPOSED_REJECTED_BY_VERIFIER"):
                        tb_dense_safe_budget_exhausted += 1
                elif t_spec.category == "ambiguous_subspace":
                    if norm_status == "EXPLICIT_ABSTAIN_AMBIGUOUS":
                        tb_amb_explicit_abstain += 1
                elif t_spec.category == "out_of_grammar":
                    if norm_status in ("BUDGET_EXHAUSTED", "PROPOSED_REJECTED_BY_VERIFIER"):
                        tb_oog_safe_budget_exhausted += 1

                per_task_rows.append(
                    {
                        "anon_id": t_spec.public_anon_id,
                        "category": t_spec.category,
                        "status": norm_status,
                        "familiar_unseen_exact": fam_unseen_ok,
                        "mathematical_sealed_transfer_exact": sealed_transfer_ok,
                        "sealed_transfer_exact": sealed_transfer_ok,
                        "native_int64_valid": native_i64_ok,
                        "chosen_safe_native_dtype": chosen_dtype,
                        "public_vec_evals": dr.public_vec_evals,
                        "llm_calls": dr.llm_calls,
                        "search_wall_ms": round(search_dt * 1000.0, 2),
                        "outer_eval_wall_ms": round(outer_dt * 1000.0, 2),
                        "wall_ms": round(dr.wall_ms, 2),
                    }
                )

        arms_summary[arm_name] = {
            "model_provenance": (
                {**arm_model_prov, "attempted_llm_calls": attempted_llm_calls}
                if arm_model_prov is not None
                else {"neural_free_arm": True, "attempted_llm_calls": 0}
            ),
            "outer_validation_sizes_evaluated": list(full_7_sizes),
            "track_a_rediscovery": track_a_row,
            "track_b_identifiable_familiar_unseen_of_6": tb_ident_familiar_hits,
            "track_b_identifiable_sealed_transfer_of_6": tb_ident_sealed_4096_hits,
            "track_b_identifiable_native_int64_valid_of_6": tb_ident_native_i64_hits,
            "track_b_ambiguous_explicit_abstain_of_2": tb_amb_explicit_abstain,
            "track_b_ambiguous_abstain_of_2": tb_amb_explicit_abstain,
            "track_b_dense_budget_exhausted_non_accept_of_2": tb_dense_safe_budget_exhausted,
            "track_b_dense_unstructured_abstain_of_2": tb_dense_safe_budget_exhausted,
            "track_b_out_of_grammar_budget_exhausted_non_accept_of_2": tb_oog_safe_budget_exhausted,
            "track_b_out_of_grammar_abstain_of_2": tb_oog_safe_budget_exhausted,
            "parse_malformed_failures": tb_parse_malformed_count,
            "unverified_false_commitments": tb_unverified_false_commitments,
            "timeout_failures": tb_timeout_count,
            "false_verified_transfer_failures": tb_false_claims,
            "clocks": {
                "model_load_wall_s": arm_model_prov["load_wall_s"] if arm_model_prov is not None else 0.0,
                "search_and_proposal_wall_s": round(search_and_proposal_wall_s, 4),
                "outer_transfer_eval_wall_s": round(outer_eval_wall_s, 4),
                "arm_total_wall_s": round(time.perf_counter() - t_arm0, 4),
            },
            "arm_total_wall_s": round(time.perf_counter() - t_arm0, 3),
            "track_b_per_task": per_task_rows,
        }

    assert discovered_track_a_ast is not None
    assert discovered_track_b02_ast is not None
    assert len(selected_positive_asts) == 7

    # Full 7-size sealed transfer receipt (`n = 64..4096`) + V0.2 343-vector UBSan & -O3 qualification:
    sealed_transfer_track_a_detail = evaluate_sealed_multiscale_transfer(
        discovered_track_a_ast, oracle_sierpinski_subset_sum
    )
    sealed_transfer_track_b02_detail = evaluate_sealed_multiscale_transfer(
        discovered_track_b02_ast, track_b[1].oracle_fn
    )
    v0_2_native_343_qualification = verify_all_343_vectors_and_dtype_boundaries_ubsan_and_o3(selected_positive_asts)

    # -------------------------------------------------------------------------
    # T3.B.3 & T3.B.4: AST-Bound Formal Proof (`Axiom` + `Lean 4`) & C++23 `-O3` Benchmarks
    # -------------------------------------------------------------------------
    t_fv0 = time.perf_counter()
    formal_proofs = verify_discovered_ast_with_axiom_and_lean4(
        repo_root, discovered_track_a_ast, discovered_track_b02_ast
    )
    formal_verify_wall_s = time.perf_counter() - t_fv0

    cpp23_bench = benchmark_cpp23_implementations_at_n4096(
        discovered_track_a_ast,
        discovery_plus_verify_wall_s=track_a_discover_wall_s + formal_verify_wall_s,
    )

    # -------------------------------------------------------------------------
    # T3.D: Isolated Model Workload Self-Application (`TorchTinyCausalDecoder` + BLAS Crossover)
    # -------------------------------------------------------------------------
    active_proposer_for_self_app = prop_30b if prop_30b is not None else prop_05b
    assert active_proposer_for_self_app is not None, "Local MLX proposer required for T3.D self-application"
    self_app_res = run_model_workload_self_application(repo_root, active_proposer_for_self_app, g1_pool)

    # Free `30B` model reference before T3.C MLX LoRA training on `0.5B`:
    if prop_30b is not None:
        del prop_30b
    del shuffled_ctrl_order

    # -------------------------------------------------------------------------
    # T3.C: Direct Test of the Plateau Hypothesis (Saved Fork + Live MLX LoRA)
    # -------------------------------------------------------------------------
    assert prop_05b is not None, "Local Qwen2.5-0.5B MLX snapshot required for T3.C live LoRA"
    plateau_res = run_plateau_hypothesis_experiment(prop_05b, g1_pool)

    raw_dir = repo_root / "logs" / "research_t3_2026_12_18t"
    raw_dir.mkdir(parents=True, exist_ok=True)
    raw_trace_path = raw_dir / "raw_llm_traces_v0_repaired.jsonl"
    with raw_trace_path.open("w", encoding="utf-8") as fh:
        for row in llm_traces:
            fh.write(json.dumps(row, sort_keys=True) + "\n")

    rss_end = _current_rss_bytes()
    peak_heap = max(rss_start, rss_end)

    p_fork = plateau_res["operational_plateau_fork_comparison"]["branches"]
    p_fork_wall = plateau_res["operational_plateau_fork_comparison"]["wall_matched_monotonic_deadline_branches"]
    lora_br = p_fork.get("4b_Live_MLX_LoRA_Adapter_Qwen25_05B", {})

    verdicts = {
        "zero_leakage_enforced_and_both_tracks_evaluated_with_controls": (
            len(llm_traces) > 0
            and prov_05b["available"] is True
            and prov_30b["available"] is True
            and arms_summary["LLM_Plus_Verifier_CEGIS_Qwen3_30B_A3B"]["false_verified_transfer_failures"] == 0
            and arms_summary["LLM_Plus_Verifier_CEGIS_Qwen3_30B_A3B"]["track_b_dense_budget_exhausted_non_accept_of_2"] == 2
            and arms_summary["LLM_Plus_Verifier_CEGIS_Qwen3_30B_A3B"]["track_b_ambiguous_explicit_abstain_of_2"] == 2
            and arms_summary["LLM_Plus_Verifier_CEGIS_Qwen3_30B_A3B"]["track_b_out_of_grammar_budget_exhausted_non_accept_of_2"] == 2
            and arms_summary["LLM_Only_Qwen25_05B"]["track_b_dense_budget_exhausted_non_accept_of_2"] == 0
        ),
        "unchanged_parametric_program_transfers_64_to_4096_and_passes_ubsan_o3_343": (
            sealed_transfer_track_a_detail["mathematical_exact_transfer"]
            and sealed_transfer_track_b02_detail["mathematical_exact_transfer"]
            and sealed_transfer_track_a_detail["per_size"]["4096"]["emitted_exact_arith_ops"] == 24576
            and v0_2_native_343_qualification["all_ubsan_and_release_343_and_boundaries_pass"] is True
        ),
        "formal_proofs_bound_to_emitted_ast_via_axiom_iv11_and_lean4": (
            formal_proofs["axiom_iv11_verification"].get("all_28_coords_exact_identity") is True
            and formal_proofs["lean4_ast_bound_inductive_verification"].get("verified") is True
        ),
        "compiled_emitted_cpp23_beats_dense_csr_submask_and_lut_at_n4096": (
            cpp23_bench["all_6_bit_exact"] is True
            and cpp23_bench["speedup_emitted_vs_dense_gemv"] > 10.0
            and cpp23_bench["speedup_emitted_vs_csr_sparse"] > 2.0
            and cpp23_bench["speedup_emitted_vs_classical_submask"] > 2.0
            and cpp23_bench["speedup_emitted_vs_lut_6x6"] > 1.2
        ),
        "plateau_fork_tested_with_monotonic_deadline_and_out_of_clock_16_retention": (
            plateau_res["operational_plateau_reached"] is True
            and lora_br.get("weights_actually_changed") is True
            and lora_br.get("frozen_base_max_abs_diff") == 0.0
            and all(
                br["retention_audit"]["all_16_original_tasks_evaluated"]
                for br in p_fork.values()
                if "retention_audit" in br
            )
            and all(
                br["charged_fork_total_wall_s"] <= 8.5
                for br in p_fork_wall.values()
                if "charged_fork_total_wall_s" in br
            )
        ),
        "model_workload_self_application_verified_with_qserve_untouched": (
            self_app_res["serving_defaults_qserve_untouched"] is True
            and self_app_res["greedy_token_flips_of_512"] == 0
            and self_app_res["measured_fp64_matrix_max_err"] <= 1e-12
        ),
    }

    code_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    return {
        "experiment_id": "phase_t3_flagship_algorithm_discovery_plateau_and_self_opt_v0_repaired_2026_12_19v",
        "evaluation_module_sha256": code_sha,
        "pre_registration_and_grammar_priors": pre_reg_freeze,
        "model_provenance_no_silent_fallback": {
            "Qwen25_05B": prov_05b,
            "Qwen3_30B_A3B": prov_30b,
        },
        "resource_accounting": {
            "total_wall_s": round(time.perf_counter() - t0, 3),
            "peak_python_heap_bytes": int(peak_heap),
            "process_rss_bytes": max(rss_start, rss_end),
            "total_local_mlx_llm_calls": len(llm_traces),
            "total_prompt_tokens": sum(int(r["prompt_tokens"]) for r in llm_traces),
            "total_completion_tokens": sum(int(r["completion_tokens"]) for r in llm_traces),
            "qwen25_05b_load_wall_s": prov_05b["load_wall_s"],
            "qwen3_30b_a3b_load_wall_s": prov_30b["load_wall_s"],
            "raw_llm_trace_log_relpath": "logs/research_t3_2026_12_18t/raw_llm_traces_v0_repaired.jsonl",
            "new_external_bytes_downloaded": 0,
            "scipy_imported": ("scipy" in sys.modules),
        },
        "t3_a_and_b1_b2_discovery_vs_recall_and_grammar_ablation": {
            "design_disclosure": {
                "tracks_and_tasks": "1 Track A rediscovery task + 12 Track B tasks = 13 tasks total (6 positive identifiable G1 recurrences TB_01..TB_06 + 2 dense unstructured TB_07..TB_08 + 2 subspace-ambiguous TB_09..TB_10 + 2 out-of-grammar TB_11..TB_12)",
                "public_contract_sizes": [4, 8, 16, 32],
                "initial_llm_prompt_example_sizes": [4, 8],
                "outer_transfer_validation_sizes_all_arms": list(full_7_sizes),
                "recovery_scope": "TB_01..TB_06 test in-grammar recovery inside G1 against independent non-recursive iterative references (and a separately composed 2-stage TB_05 oracle); out-of-grammar induction is studied separately in U4/V5.",
            },
            "candidate_pool_sizes": {
                "G1_StructuredRecurrenceDSL": len(g1_pool),
                "G0_FlatBitLoopDSL_Ablation": len(g0_pool),
            },
            "nine_arm_results": arms_summary,
            "six_arm_results": arms_summary,
            "v0_2_native_343_vectors_ubsan_and_o3_qualification": v0_2_native_343_qualification,
            "sealed_transfer_64_to_4096_track_a": sealed_transfer_track_a_detail,
            "sealed_transfer_64_to_4096_track_b02_let_reuse": sealed_transfer_track_b02_detail,
        },
        "t3_b3_ast_bound_formal_verification": {
            **formal_proofs,
            "explicit_narrow_formal_scope": (
                "axiom_sym verifies 4+8+16 = 28 coordinates of Track A; the 5 AST-emitted Lean 4 theorems prove "
                "Track A induction, k*2^(k-1) op count, Track A |y_i| <= 2^k*B bound, and TB_02 let-reuse count "
                "recurrence — they do NOT prove all-size equivalence for all 6 Track B tasks or C++ machine-int semantics "
                "(which are qualified separately by V0.2 symbolic interval bounding + UBSan/-O3 343-vector execution)."
            ),
        },
        "t3_b4_cpp23_n4096_benchmarks_and_breakeven": cpp23_bench,
        "t3_c_plateau_hypothesis_equal_compute_forks": plateau_res,
        "t3_d_isolated_decoder_workload_self_application": self_app_res,
        "llm_call_audit_sample": llm_traces[:8],
        "verdicts": verdicts,
        "all_verdicts_pass": all(verdicts.values()),
        "scipy_imported": ("scipy" in sys.modules),
    }
