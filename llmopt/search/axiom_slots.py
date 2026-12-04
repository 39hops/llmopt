"""External-slot callbacks for axiom's hybrid engine config.

Axiom's C++ successors()/verify_edge take a named-callback
registry; absent slots cost coverage, never soundness. This module
is llmopt's half of the contract: the sympy-powered slots, each
fork-walled (the nine-pathologies doctrine — no sympy call is
safely boxed except by fork).

Slots:
- heurisch(node_sstr) -> list[str]      (the L6 unlock: +21 by
  both engines' measurement; proposals only — axiom's verify_edge
  still gates every result)
- equivalence(lhs_sstr, rhs_sstr) -> "EQUIVALENT" |
  "NOT_EQUIVALENT" | "UNDECIDED"        (the UNDECIDED fallback
  from the qualification amendment)

Both return conservatively on wall/error: heurisch -> [],
equivalence -> "UNDECIDED".
"""
from __future__ import annotations

import multiprocessing as mp

_WALL_S = 60  # matches the engine's i_heurisch RULE_WALL


def _heurisch_worker(node_s: str, q) -> None:
    import sympy as sp

    from llmopt.search.rules import i_heurisch
    node = sp.sympify(node_s)
    if not isinstance(node, sp.Integral):
        q.put([])
        return
    # LANGUAGE BOUNDARY: sympy's heurisch knows special functions
    # (measured: the desert integral returns sqrt(pi)*erf(x)/2 —
    # mathematically valid, and it would smuggle erf into the
    # closed system's vocabulary through a side door). The closed
    # language is elementary-only; results outside it are REJECTED
    # here, not verified downstream (Liouville-boundary doctrine:
    # vocabulary changes are design decisions, never side effects).
    # (sqrt lives as Pow, never in atoms(Function) — omit; every
    # entry here must be a CLASS or isinstance breaks)
    _ELEMENTARY = (sp.sin, sp.cos, sp.tan, sp.exp, sp.log, sp.atan,
                   sp.asin, sp.acos, sp.Abs)
    out = []
    for r in i_heurisch(node):
        bad = [f for f in r.atoms(sp.Function)
               if not isinstance(f, _ELEMENTARY)]
        if not bad:
            out.append(sp.sstr(r))
    q.put(out)


def heurisch(node_sstr: str) -> list[str]:
    ctx = mp.get_context("fork")
    q = ctx.Queue()
    pr = ctx.Process(target=_heurisch_worker, args=(node_sstr, q))
    pr.start()
    pr.join(_WALL_S)
    if pr.is_alive():
        pr.kill()
        pr.join()
        return []
    try:
        return q.get(timeout=5)
    except Exception:
        return []


def _iv_atan(u, iv):
    """Certified outward-rounded interval enclosure for strictly increasing atan(u) on R
    (mpmath.iv omits atan natively; evaluating endpoints at dps+20 with conservative
    10^-(dps+10) outward pad strictly encloses [atan(u.a), atan(u.b)])."""
    import mpmath

    with mpmath.workprec(iv.prec + 64):
        lo = mpmath.atan(mpmath.mpf(u.a))
        hi = mpmath.atan(mpmath.mpf(u.b))
        pad = mpmath.ldexp(mpmath.mpf(1), -(iv.prec + 32))
        return iv.mpf([lo - pad, hi + pad])


def _eval_iv_ast(expr, env, iv):
    """Certified outward-rounded real interval evaluator over SymPy AST.

    Every Rational(p, q) is constructed as iv.mpf(p) / iv.mpf(q) (never binary64),
    and branch-sensitive functions refuse out-of-domain intervals by raising ValueError
    so callers conservatively return UNDECIDED instead of a false disproof.
    """
    import sympy as sp

    if isinstance(expr, sp.Integer):
        return iv.mpf(int(expr))
    if isinstance(expr, sp.Rational):
        return iv.mpf(int(expr.p)) / iv.mpf(int(expr.q))
    if expr is sp.pi:
        return iv.pi
    if expr is sp.E:
        return iv.e
    if isinstance(expr, sp.Symbol):
        if expr in env:
            return env[expr]
        raise ValueError(f"unbound symbol {expr}")
    if isinstance(expr, sp.Add):
        acc = iv.mpf(0)
        for a in expr.args:
            acc = acc + _eval_iv_ast(a, env, iv)
        return acc
    if isinstance(expr, sp.Mul):
        acc = iv.mpf(1)
        for a in expr.args:
            acc = acc * _eval_iv_ast(a, env, iv)
        return acc
    if isinstance(expr, sp.Pow):
        base = _eval_iv_ast(expr.base, env, iv)
        exp = expr.exp
        if isinstance(exp, sp.Integer):
            n = int(exp)
            if n < 0 and (0 in base):
                raise ValueError("pole in negative integer power")
            return base ** n
        if isinstance(exp, sp.Rational) and int(exp.q) == 2:
            if float(base.a) <= 0.0:
                raise ValueError("non-positive base in half-integer power")
            return iv.sqrt(base) ** int(exp.p)
        if float(base.a) <= 0.0:
            raise ValueError("non-positive base in general power")
        return iv.exp(_eval_iv_ast(exp, env, iv) * iv.log(base))
    if isinstance(expr, sp.sin):
        return iv.sin(_eval_iv_ast(expr.args[0], env, iv))
    if isinstance(expr, sp.cos):
        return iv.cos(_eval_iv_ast(expr.args[0], env, iv))
    if isinstance(expr, sp.tan):
        u = _eval_iv_ast(expr.args[0], env, iv)
        c = iv.cos(u)
        if 0 in c:
            raise ValueError("tan pole")
        return iv.sin(u) / c
    if isinstance(expr, sp.exp):
        return iv.exp(_eval_iv_ast(expr.args[0], env, iv))
    if isinstance(expr, sp.log):
        u = _eval_iv_ast(expr.args[0], env, iv)
        if float(u.a) <= 0.0:
            raise ValueError("non-positive log argument")
        return iv.log(u)
    if isinstance(expr, sp.atan):
        return _iv_atan(_eval_iv_ast(expr.args[0], env, iv), iv)
    if isinstance(expr, sp.asin):
        u = _eval_iv_ast(expr.args[0], env, iv)
        if float(u.a) <= -1.0 or float(u.b) >= 1.0:
            raise ValueError("asin branch boundary")
        # asin(u) = atan(u / sqrt(1 - u^2)) for certified interval enclosure on (-1, 1)
        return _iv_atan(u / iv.sqrt(iv.mpf(1) - u * u), iv)
    if isinstance(expr, sp.acos):
        u = _eval_iv_ast(expr.args[0], env, iv)
        if float(u.a) <= -1.0 or float(u.b) >= 1.0:
            raise ValueError("acos branch boundary")
        return iv.pi / iv.mpf(2) - _iv_atan(u / iv.sqrt(iv.mpf(1) - u * u), iv)
    if isinstance(expr, sp.Abs):
        return abs(_eval_iv_ast(expr.args[0], env, iv))
    raise ValueError(f"unsupported node {type(expr).__name__}")


def _equiv_worker(lhs: str, rhs: str, q) -> None:
    import mpmath
    import sympy as sp

    lhs_e = sp.sympify(lhs)
    rhs_e = sp.sympify(rhs)
    d = sp.simplify(lhs_e - rhs_e)
    if d == 0:
        q.put("EQUIVALENT")
        return
    if d.is_number and d.is_real is True and d.is_zero is False:
        q.put("NOT_EQUIVALENT")
        return

    # Certified outward-rounded interval disproof inside (-1/5, 1/5) (safely inside
    # principal branch domains of asin(2*x), acos(2*x), log(1+x)). NOT_EQUIVALENT is
    # emitted ONLY when 0 is strictly excluded from the enclosure at >= 2 rational points;
    # ill-conditioned near-zeros and domain/branch boundaries return UNDECIDED.
    iv = mpmath.iv
    old_dps = iv.dps
    iv.dps = 35
    try:
        frees = sorted(d.free_symbols, key=str)
        if not frees:
            try:
                val_iv = _eval_iv_ast(d, {}, iv)
                if 0 not in val_iv and not mpmath.isnan(val_iv.a) and not mpmath.isnan(val_iv.b):
                    q.put("NOT_EQUIVALENT")
                    return
            except Exception:
                pass
            q.put("UNDECIDED")
            return

        # 5 coprime rational probe offsets strictly inside (-1/5, 1/5)
        probes = (
            (7, 100),
            (-11, 100),
            (13, 100),
            (-17, 100),
            (19, 100),
        )
        hits = 0
        for p_num, p_den in probes:
            try:
                env = {
                    sym: (iv.mpf(p_num + 2 * idx) / iv.mpf(p_den + 10 * idx))
                    for idx, sym in enumerate(frees)
                }
                val_iv = _eval_iv_ast(d, env, iv)
                if (
                    not mpmath.isnan(val_iv.a)
                    and not mpmath.isnan(val_iv.b)
                    and not mpmath.isinf(val_iv.a)
                    and not mpmath.isinf(val_iv.b)
                    and (0 not in val_iv)
                ):
                    hits += 1
                    if hits >= 2:
                        q.put("NOT_EQUIVALENT")
                        return
            except Exception:
                continue
        q.put("UNDECIDED")
    finally:
        iv.dps = old_dps


def equivalence(lhs_sstr: str, rhs_sstr: str) -> str:
    ctx = mp.get_context("fork")
    q = ctx.Queue()
    pr = ctx.Process(target=_equiv_worker,
                     args=(lhs_sstr, rhs_sstr, q))
    pr.start()
    pr.join(_WALL_S)
    if pr.is_alive():
        pr.kill()
        pr.join()
        return "UNDECIDED"
    try:
        return q.get(timeout=5)
    except Exception:
        return "UNDECIDED"


SLOTS = {"heurisch": heurisch, "equivalence": equivalence}
