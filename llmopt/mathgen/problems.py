"""Verifiable calculus problem generator (sympy-grounded).

The point: training/eval data whose correctness is machine-checked, not
judged. Every problem carries a symbolic answer and a check() that
accepts any algebraically equivalent form — `2*x + 2` == `2*(x + 1)` —
so the metric is mathematical correctness, not string match.

Tasks:
- differentiate: d/dx of a sampled expression (answer: sympy diff).
- integrate: antiderivative. Sampled in reverse — draw F, present
  F' as the integrand — so every problem has an elementary answer.
  check() differentiates the prediction: any valid antiderivative
  passes, +C included.
- limit: rational 0/0 forms built by planting a common (x - a) factor;
  answer via factor cancellation (checked against sympy.limit).

Difficulty levels: 1 = polynomials; 2 = + sin/cos/exp; 3 = + products
and compositions (chain rule territory). Deterministic per seed.
"""

from __future__ import annotations

import ast
import random
from dataclasses import dataclass, field

import sympy as sp
from sympy.parsing.sympy_parser import parse_expr

X = sp.Symbol("x")
_PARSE_LOCALS = {
    "x": X, "sin": sp.sin, "cos": sp.cos, "tan": sp.tan, "exp": sp.exp,
    "log": sp.log, "ln": sp.log, "sqrt": sp.sqrt, "pi": sp.pi, "E": sp.E,
    "e": sp.E, "C": sp.Symbol("C"), "Matrix": sp.Matrix, "I": sp.I,
    "i": sp.I, "y": sp.Symbol("y"), "t": sp.Symbol("t"),
    "n": sp.Symbol("n"), "k": sp.Symbol("k"),
}

# Restricted global_dict: prevents parse_expr(..., evaluate=True) from
# invoking SymPy solvers/operators (diff, integrate, limit, Integral,
# Derivative, Limit, Sum, dsolve, solve, etc.) on model output.
_PARSE_GLOBALS = {
    "__builtins__": {},
    "Symbol": sp.Symbol,
    "Integer": sp.Integer,
    "Float": sp.Float,
    "Rational": sp.Rational,
    "Tuple": sp.Tuple,
    "Matrix": sp.Matrix,
    "abs": sp.Abs,
    "Abs": sp.Abs,
    "oo": sp.oo,
    "zoo": sp.zoo,
    "nan": sp.nan,
    "asin": sp.asin,
    "acos": sp.acos,
    "atan": sp.atan,
    "sinh": sp.sinh,
    "cosh": sp.cosh,
    "tanh": sp.tanh,
    "sec": sp.sec,
    "csc": sp.csc,
    "cot": sp.cot,
    "factorial": sp.factorial,
}


_ALLOWED_CALL_NAMES = frozenset({
    "sin", "cos", "tan", "exp", "log", "ln", "sqrt", "abs", "Abs",
    "asin", "acos", "atan", "sinh", "cosh", "tanh", "sec", "csc", "cot",
    "factorial", "Rational", "Integer", "Float", "Tuple", "Matrix",
})

_ALLOWED_AST_NODES = (
    ast.Expression, ast.BinOp, ast.UnaryOp, ast.Constant, ast.Name,
    ast.Call, ast.Tuple, ast.List, ast.Load,
    ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.Mod, ast.FloorDiv,
    ast.UAdd, ast.USub,
)


def _ast_safe_math(text: str, max_nodes: int = 250) -> bool:
    """Fail-closed AST validator run before sympy's eval-based parse_expr.

    Rejects syntax errors (preventing SymPy tokenizer bypasses such as
    ``(x**2).diff(x) + 0!``), attribute access, subscripts, lambdas,
    comprehensions, and any call not in _ALLOWED_CALL_NAMES.
    """
    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError:
        return False
    nodes = list(ast.walk(tree))
    if len(nodes) > max_nodes:
        return False
    for node in nodes:
        if not isinstance(node, _ALLOWED_AST_NODES):
            return False
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name):
                return False
            if node.func.id not in _ALLOWED_CALL_NAMES:
                return False
    return True


def parse_answer(text: str):
    """Parse a model-produced expression. Returns None on garbage or
    disallowed solver/operator calls (diff, integrate, limit, .diff(), etc.)."""
    text = text.strip().rstrip(".")
    if "=" in text:  # tolerate "F(x) = ..." style
        text = text.split("=")[-1].strip()
    if not text or not _ast_safe_math(text):
        return None
    try:
        return parse_expr(
            text, local_dict=_PARSE_LOCALS, global_dict=_PARSE_GLOBALS,
            evaluate=True,
        )
    except Exception:
        return None


@dataclass(frozen=True)
class Problem:
    prompt: str
    answer: str          # canonical answer text (for training targets)
    kind: str            # differentiate | integrate | limit
    level: int
    _expr: object = field(compare=False, repr=False)  # task-specific payload

    def check(self, prediction: str) -> bool:
        if self.kind in ("prove_ind", "prove_discover"):
            # multi-line proof answers: keep the full prediction
            from llmopt.mathgen.proofs import (check_discovery,
                                               check_induction)
            if "Answer:" in prediction:
                prediction = prediction.rsplit("Answer:", 1)[1]
            checker = (check_induction if self.kind == "prove_ind"
                       else check_discovery)
            return checker(self._expr, prediction)
        if "Answer:" in prediction:
            tail = prediction.rsplit("Answer:", 1)[1].strip()
            prediction = tail.splitlines()[0] if tail else ""
        pred = parse_answer(prediction)
        if pred is None:
            return False
        try:
            if self.kind in ("integrate", "cint"):
                # any antiderivative is correct: F'(pred) must equal integrand,
                # but unevaluated Integral(...) expressions are not antiderivatives
                if pred.has(sp.Integral):
                    return False
                pred = pred.subs(sp.Symbol("C"), 0)
                diff_expr = sp.diff(pred, X) - self._expr
                if sp.simplify(diff_expr) == 0:
                    return True
                return sp.simplify(sp.expand_trig(diff_expr)) == 0
            if self.kind == "differentiate" and pred.has(sp.Derivative):
                return False
            if self.kind == "limit" and pred.has(sp.Limit):
                return False
            if self._expr in (sp.oo, -sp.oo, sp.zoo):
                return pred == self._expr
            if self.kind == "eigenvalues":
                # multiset equality, any order
                got = pred if isinstance(pred, (tuple, list)) else (pred,)
                return sorted(sp.sympify(g) for g in got) == self._expr
            if self.kind == "matrix_inverse":
                # verify, don't compare: A @ prediction must be identity
                got = sp.Matrix(pred)
                a = self._expr
                return got.shape == a.shape and sp.simplify(a * got) == sp.eye(a.rows)
            if self.kind == "ode":
                # verify against the equation + initial conditions, so any
                # equivalent closed form passes
                eq, x0, y0, *rest = self._expr
                y = sp.Function("y")
                if not bool(sp.checkodesol(eq, sp.Eq(y(X), pred))[0]):
                    return False
                if sp.simplify(pred.subs(X, x0) - y0) != 0:
                    return False
                if rest:  # second-order: y'(x0) must match too
                    return sp.simplify(sp.diff(pred, X).subs(X, x0) - rest[0]) == 0
                return True
            if self.kind == "drec":
                # verify, don't compare: prediction must satisfy the
                # recurrence for symbolic n AND the initial conditions
                eq, inits = self._expr
                a = sp.Function("a")
                n_ = sp.Symbol("n")

                def val(expr_n):
                    return pred.subs(n_, expr_n)

                res = eq.rhs - eq.lhs
                res = res.replace(a, lambda arg: val(arg))
                if sp.simplify(res) != 0:
                    return False
                return all(sp.simplify(val(key.args[0]) - v) == 0
                           for key, v in inits.items())
            return sp.simplify(pred - self._expr) == 0
        except Exception:
            return False


def _atom(rng: random.Random, level: int):
    c = rng.randint(1, 9) * rng.choice([1, 1, 1, -1])
    n = rng.randint(1, 3 if level == 1 else 5)
    choices = [c * X**n, c * X**n, c * X, sp.Integer(c)]
    if level >= 2:
        choices += [c * sp.sin(X), c * sp.cos(X), c * sp.exp(X), c * sp.log(X)]
    return rng.choice(choices)


def _expression(rng: random.Random, level: int):
    if level <= 2:
        return sum(_atom(rng, level) for _ in range(rng.randint(2, 4)))
    if level >= 9:
        return _expression_l9(rng)
    if level >= 8:
        return _expression_l8(rng)
    if level >= 7:
        return _expression_l7(rng)
    if level >= 6:
        return _expression_l6(rng)
    if level >= 5:
        return _expression_l5(rng)
    if level >= 4:
        return _expression_l4(rng)
    kind = rng.choice(["product", "compose", "mixed"])
    if kind == "product":
        return _atom(rng, 2) * _atom(rng, 2)
    if kind == "compose":
        inner = (rng.randint(1, 5) * X ** rng.randint(1, 3)
                 + rng.randint(-4, 4) * X + rng.randint(0, 5))
        outer = rng.choice([sp.sin, sp.cos, sp.exp])
        return outer(inner)
    return _atom(rng, 2) * _atom(rng, 2) + _atom(rng, 2)


def _expression_l4(rng: random.Random):
    """Level 4 (expert-iteration frontier): depth-3 compositions,
    composed products, chained-u-sub shapes, and sums of two. The
    space must stay wide — collision guard in tests/test_mathgen_l4.py
    (repo scar tissue: two real contamination incidents)."""
    def poly():
        while True:  # x-terms can cancel (3x - 3x + c): redraw
            p = (rng.randint(1, 5) * X ** rng.randint(1, 3)
                 + rng.randint(-4, 4) * X + rng.randint(0, 5))
            if p.has(X):
                return p

    def deep():
        outer = rng.choice([sp.sin, sp.cos, sp.exp])
        mid = rng.choice([sp.sin, sp.cos, sp.sqrt])
        return rng.randint(1, 9) * outer(poly() + mid(rng.randint(1, 9) * X))

    def composed_product():
        outer = rng.choice([sp.sin, sp.cos, sp.exp])
        return _atom(rng, 2) * outer(poly()) * rng.randint(1, 9)

    def chained():
        g = poly()
        fn = rng.choice([sp.sin, sp.cos, sp.exp])
        return rng.randint(1, 9) * sp.diff(g, X) * fn(g) ** rng.randint(1, 4)

    kind = rng.choice(["deep", "composed_product", "chained", "sum2"])
    if kind == "deep":
        return deep()
    if kind == "composed_product":
        return composed_product()
    if kind == "chained":
        return chained()
    parts = [deep(), composed_product(), chained()]
    rng.shuffle(parts)
    return parts[0] + parts[1]


def _expression_l5(rng: random.Random):
    """Level 5 (2026-07-09, magic-estimator saturation at L4: 806/827
    solved at budget 200). Antiderivative families the L4 shapes never
    produce: cross-family products (exp*trig — the double-by-parts
    trick), inverse trig, log powers, sqrt compositions, and sums of
    two. Same wide-space discipline as L4 (contamination scar tissue)."""
    def poly():
        while True:
            p = (rng.randint(1, 5) * X ** rng.randint(1, 3)
                 + rng.randint(-4, 4) * X + rng.randint(0, 5))
            if p.has(X):
                return p

    def cross():  # F = exp(ax)*trig(bx): integrand needs the cycle trick
        a, b = rng.randint(1, 4), rng.randint(1, 4)
        return (rng.randint(1, 9) * sp.exp(a * X)
                * rng.choice([sp.sin, sp.cos])(b * X))

    def inv_trig():
        return rng.randint(1, 9) * rng.choice([sp.atan, sp.asin])(
            rng.randint(1, 3) * X) + rng.randint(1, 5) * X

    def log_power():
        return (rng.randint(1, 9) * X ** rng.randint(1, 3)
                * sp.log(rng.randint(1, 5) * X) ** rng.randint(1, 2))

    def root():
        return rng.randint(1, 9) * sp.sqrt(poly()) * poly()

    kind = rng.choice(["cross", "inv_trig", "log_power", "root", "sum2"])
    if kind == "sum2":
        parts = [cross(), inv_trig(), log_power()]
        rng.shuffle(parts)
        return parts[0] + parts[1]
    return {"cross": cross, "inv_trig": inv_trig,
            "log_power": log_power, "root": root}[kind]()


def _expression_l6(rng: random.Random):
    """Level 6 (2026-07-11, engine at 95.6% same-seed L5): coordination
    depth. Same families as L5 but the winning derivation needs MORE
    COORDINATED plies — triple sums (three families interleaved),
    cross-products (log-power x trig), quotient antiderivatives
    (integrand = quotient-rule debris that must be re-assembled), and
    deep-argument terms (trig/exp of degree-2 arguments). Wide-space
    discipline as always (contamination scar tissue)."""
    def poly(dmax=3):
        while True:
            p = (rng.randint(1, 5) * X ** rng.randint(2, dmax)
                 + rng.randint(-4, 4) * X + rng.randint(0, 5))
            if p.has(X):
                return p

    def l5():
        return _expression_l5(random.Random(f"l6-sub-{rng.random()}"))

    def triple():
        return l5() + l5() + l5()

    def cross_prod():
        a = (rng.randint(1, 6) * X ** rng.randint(1, 2)
             * sp.log(rng.randint(1, 4) * X))
        b = rng.choice([sp.sin, sp.cos])(rng.randint(1, 3) * X)
        return a * b

    def quotient():
        return poly() / poly(2) + rng.randint(1, 5) * X

    def deep_arg():
        return (rng.randint(1, 6)
                * rng.choice([sp.sin, sp.cos, sp.exp])(poly(2)))

    kind = rng.choice(["triple", "cross_prod", "quotient",
                       "deep_arg", "deep_sum"])
    if kind == "deep_sum":
        return deep_arg() + l5()
    return {"triple": triple, "cross_prod": cross_prod,
            "quotient": quotient, "deep_arg": deep_arg}[kind]()


def _expression_l7(rng: random.Random):
    """Level 7: nesting — compositions of compositions. F built from
    outer(inner) chains two-deep (trig(log(poly)), exp(trig(ax)),
    log(poly)*atan(bx), odd sqrt powers), plus sums pairing a nested
    term with an L6 draw. The integrands are chain-rule cascades:
    every ply of the winning line must undo one layer."""
    def poly(dmax=2):
        while True:
            p = (rng.randint(1, 4) * X ** rng.randint(1, dmax)
                 + rng.randint(-3, 3) * X + rng.randint(0, 4))
            if p.has(X):
                return p

    def nest2():
        inner = rng.choice([
            sp.log(poly()),
            rng.choice([sp.sin, sp.cos])(rng.randint(1, 3) * X),
            poly(),
        ])
        outer = rng.choice([sp.sin, sp.cos, sp.exp, sp.log])
        return rng.randint(1, 6) * outer(inner)

    def nest_prod():
        return nest2() * rng.choice(
            [X ** rng.randint(1, 2), sp.log(rng.randint(1, 4) * X)])

    def atan_log():
        return (rng.randint(1, 6) * sp.log(poly())
                * sp.atan(rng.randint(1, 3) * X))

    def root_wrap():
        return rng.randint(1, 6) * sp.sqrt(poly()) ** rng.choice([1, 3])

    kind = rng.choice(["nest2", "nest_prod", "atan_log",
                       "root_wrap", "nest_sum"])
    if kind == "nest_sum":
        return nest2() + _expression_l6(
            random.Random(f"l7-sub-{rng.random()}"))
    return {"nest2": nest2, "nest_prod": nest_prod,
            "atan_log": atan_log, "root_wrap": root_wrap}[kind]()


def _expression_l8(rng: random.Random):
    """Level 8 (2026-07-11): built FROM the measured residue, not from
    imagination. The engine closed L5 100% and leads sympy at L6/L7;
    estimator v6's cost-rho collapsed to 0.578 because the generator
    was saturated — the judge starved by the judged. L8 families are
    the engine's actual remaining failure modes: orbital COMBINATIONS
    (trig(log), sqrt x log — single orbitals are solved, their products
    are not), sqrt monsters (L6's last open problem), and three-deep
    nesting. Wide-space discipline as always (contamination scar
    tissue). NOTE: make_integrate on L8 inherits the L4/L5 fork-
    isolation rule — simplify(diff(F)) on these F's can hang."""
    def poly(dmax=2, dmin=1):
        while True:
            p = (rng.randint(1, 4) * X ** rng.randint(dmin, dmax)
                 + rng.randint(-3, 3) * X + rng.randint(0, 4))
            if p.has(X):
                return p

    def trig_log():  # F = trig(log(p)) [* x^j]: the L7 residue itself
        t = rng.choice([sp.sin, sp.cos])(sp.log(poly()))
        return rng.randint(1, 6) * t * X ** rng.randint(0, 2)

    def sqrt_log():  # F = sqrt(p) * log(q): combination orbital
        return (rng.randint(1, 6) * sp.sqrt(poly())
                * sp.log(poly()))

    def sqrt_monster():  # deg-3 inner, odd power, poly rider
        return (rng.randint(1, 6)
                * sp.sqrt(poly(dmax=3, dmin=2)) ** rng.choice([1, 3])
                * X ** rng.randint(0, 2))

    def nest3():  # three-deep: every ply must undo one layer
        inner = sp.log(poly())
        mid = rng.choice([sp.sin, sp.cos])(inner)
        outer = rng.choice([sp.exp, lambda e: e ** 2,
                            lambda e: rng.randint(1, 4) * e])
        return outer(mid)

    def combo_sum():  # a combination plus an L7 draw: depth AND width
        return trig_log() + _expression_l7(
            random.Random(f"l8-sub-{rng.random()}"))

    kind = rng.choice(["trig_log", "sqrt_log", "sqrt_monster",
                       "nest3", "combo_sum"])
    return {"trig_log": trig_log, "sqrt_log": sqrt_log,
            "sqrt_monster": sqrt_monster, "nest3": nest3,
            "combo_sum": combo_sum}[kind]()


def _expression_l9(rng: random.Random):
    """Level 9a (2026-07-20): the continent's coastline — built from
    the gen-6 residue and the spectrum-dial finding (family mix is a
    DESIGN CHOICE: exp/log/sqrt-adjacent fusions weighted up, since
    the diet sets the committee). Families: sqrt-of-quadratic (the
    one NEW rule family — trig-sub territory), exp*trig cyclic
    products, fused quotients (multi-family numerator over shared
    poly), and double-nested combos of L8 draws. Same wide-space
    discipline; same fork-isolation caveat as L8."""
    def poly(dmax=2, dmin=1):
        while True:
            p = (rng.randint(1, 4) * X ** rng.randint(dmin, dmax)
                 + rng.randint(-3, 3) * X + rng.randint(0, 4))
            if p.has(X):
                return p

    def sqrt_quad():  # NEW rule family: sqrt(quadratic), +- powers
        q = (rng.randint(1, 3) * X ** 2 + rng.randint(-2, 2) * X
             + rng.randint(1, 5))
        return (rng.randint(1, 6) * X ** rng.randint(0, 1)
                * sp.sqrt(q) ** rng.choice([1, -1]))

    def exp_trig_cyclic():  # e^{ax} * trig(bx): cyclic by-parts
        return (rng.randint(1, 5)
                * sp.exp(rng.randint(1, 3) * X)
                * rng.choice([sp.sin, sp.cos])(rng.randint(1, 4) * X))

    def fused_quotient():  # multi-family numerator / shared poly
        q = poly()
        num = (rng.randint(1, 4) * rng.choice([sp.sin, sp.cos])(sp.log(q))
               + rng.randint(1, 4) * X * sp.exp(rng.randint(1, 2) * X)
               * 0 ** rng.randint(0, 1)  # exp rider on half the draws
               + rng.randint(1, 4) * sp.log(q))
        return num / q

    def deep_combo():  # two L8 draws fused as a quotient
        a = _expression_l8(random.Random(f"l9-sub-{rng.random()}"))
        b = poly()
        return a / b + rng.randint(1, 4) * sp.log(b)

    kind = rng.choice(["sqrt_quad", "exp_trig_cyclic",
                       "fused_quotient", "deep_combo",
                       "exp_trig_cyclic", "fused_quotient"])
    return {"sqrt_quad": sqrt_quad,
            "exp_trig_cyclic": exp_trig_cyclic,
            "fused_quotient": fused_quotient,
            "deep_combo": deep_combo}[kind]()


def _cexpr(rng: random.Random, level: int):
    """Complex-coefficient expression (spec: mathgen-expansion Part A).
    Level 1: Gaussian-integer-coefficient polynomials; 2: + e^{ikx}
    atoms; 3: products/compositions."""
    def gauss():
        while True:
            z = rng.randint(-4, 4) + rng.randint(-4, 4) * sp.I
            if z != 0:
                return z

    def catom():
        choices = [gauss() * X ** rng.randint(1, 4), gauss() * X]
        if level >= 2:
            choices += [gauss() * sp.exp(sp.I * rng.randint(1, 5) * X),
                        gauss() * sp.exp((rng.randint(-2, 2)
                                          + rng.randint(1, 3) * sp.I) * X)]
        return rng.choice(choices)

    if level <= 2:
        return sum(catom() for _ in range(rng.randint(2, 3)))
    return catom() * catom() + catom()


def make_cdiff(level: int, seed: int) -> Problem:
    rng = random.Random(f"cdiff-{level}-{seed}")  # string seed
    f = _cexpr(rng, level)
    ans = sp.diff(f, X)
    return Problem(
        prompt=f"Differentiate with respect to x (I is the imaginary "
               f"unit): {sp.sstr(f)}",
        answer=sp.sstr(ans), kind="cdiff", level=level, _expr=ans,
    )


def make_cint(level: int, seed: int) -> Problem:
    rng = random.Random(f"cint-{level}-{seed}")
    F = _cexpr(rng, level)
    integrand = sp.simplify(sp.diff(F, X))
    if integrand == 0:
        return make_cint(level, seed + 1_000_003)
    # check() verifies by differentiating (shared with "integrate"):
    # any antiderivative mod complex constant passes
    return Problem(
        prompt=f"Find an antiderivative (I is the imaginary unit) "
               f"of: {sp.sstr(integrand)}",
        answer=sp.sstr(F), kind="cint", level=level, _expr=integrand,
    )


N = sp.Symbol("n")


def make_sum(level: int, seed: int) -> Problem:
    """Closed form of sum_{k=1}^{n} p(k). Answer checked by symbolic
    equality in n — any equivalent form passes."""
    rng = random.Random(f"dsum-{level}-{seed}")  # string seed
    k = sp.Symbol("k")
    deg = rng.randint(1, 2 if level == 1 else 3)
    p = sum(rng.randint(1, 6) * k**d for d in range(deg + 1))
    closed = sp.factor(sp.summation(p, (k, 1, N)))
    return Problem(
        prompt=f"Find the closed form of the sum of {sp.sstr(p)} "
               f"for k from 1 to n:",
        answer=sp.sstr(closed), kind="dsum", level=level, _expr=closed,
    )


def make_recurrence(level: int, seed: int) -> Problem:
    """Solve a(n) = c1*a(n-1) [+ c2*a(n-2)] with initial conditions.
    check() VERIFIES the prediction satisfies recurrence + initials
    (the ODE-check pattern) rather than comparing to one closed form."""
    rng = random.Random(f"drec-{level}-{seed}")
    a = sp.Function("a")
    if level == 1:
        c1, a0 = rng.randint(2, 5), rng.randint(1, 6)
        eq = sp.Eq(a(N), c1 * a(N - 1))
        inits = {a(0): a0}
        prompt = (f"Solve the recurrence a(n) = {c1}*a(n-1) with "
                  f"a(0) = {a0}. Give a(n) in closed form:")
    else:
        while True:  # distinct real roots keep closed forms clean
            c1, c2 = rng.randint(1, 4), rng.randint(1, 4)
            disc = c1**2 + 4 * c2
            if sp.sqrt(disc).is_rational:
                break
        a0, a1 = rng.randint(0, 4), rng.randint(1, 5)
        eq = sp.Eq(a(N), c1 * a(N - 1) + c2 * a(N - 2))
        inits = {a(0): a0, a(1): a1}
        prompt = (f"Solve the recurrence a(n) = {c1}*a(n-1) + {c2}*a(n-2) "
                  f"with a(0) = {a0}, a(1) = {a1}. Give a(n) in closed form:")
    sol = sp.rsolve(eq, a(N), inits)
    return Problem(
        prompt=prompt, answer=sp.sstr(sol), kind="drec", level=level,
        _expr=(eq, inits),
    )


def make_taylor(level: int, seed: int) -> Problem:
    """Taylor polynomial of degree d about x=a. Level 1: Maclaurin
    (a=0) of table functions; 2: shifted centers; 3: composites
    (the special cases live in what sympy's series returns)."""
    rng = random.Random(f"taylor-{level}-{seed}")  # string seed
    base = rng.choice([sp.sin(X), sp.cos(X), sp.exp(X), sp.log(1 + X),
                       1 / (1 - X)])
    if level >= 3:
        base = base.subs(X, rng.randint(2, 3) * X ** rng.randint(1, 2))
    a = 0 if level == 1 else rng.randint(-1, 2)
    d = rng.randint(2, 4)
    if a != 0 and base.subs(X, a) in (sp.zoo, sp.nan):  # singular center
        return make_taylor(level, seed + 1_000_003)
    poly = sp.series(base, X, a, d + 1).removeO()
    return Problem(
        prompt=f"Find the Taylor polynomial of degree {d} of "
               f"{sp.sstr(base)} about x = {a}:",
        answer=sp.sstr(sp.expand(poly)), kind="taylor", level=level,
        _expr=sp.expand(poly),
    )


def make_continuity(level: int, seed: int) -> Problem:
    """Find c making a piecewise function continuous at the seam:
    f(x) = p(x) for x < a, c*q(x)+r for x >= a. Verifiable: the two
    one-sided limits must agree at a — check() solves nothing, it
    substitutes the prediction and compares seam values."""
    rng = random.Random(f"cont-{level}-{seed}")
    a = rng.randint(-2, 2)
    while True:  # p(a) must be finite (log(x) at a<=0 -> zoo/nan)
        p = _expression(rng, min(level, 2))
        v = p.subs(X, a)
        if v.is_finite and not v.has(sp.zoo, sp.nan):
            break
    while True:
        q = _expression(rng, min(level, 2))
        vq = q.subs(X, a)
        if vq != 0 and vq.is_finite:
            break
    r = rng.randint(-5, 5)
    # continuity at a: p(a) = c*q(a) + r  =>  c = (p(a) - r)/q(a)
    c_true = sp.Rational(1, 1) * (p.subs(X, a) - r) / q.subs(X, a)
    return Problem(
        prompt=f"Find the constant c that makes f continuous at "
               f"x = {a}, where f(x) = {sp.sstr(p)} for x < {a} and "
               f"f(x) = c*({sp.sstr(q)}) + {r} for x >= {a}:",
        answer=sp.sstr(c_true), kind="continuity", level=level,
        _expr=c_true,
    )


def make_differentiate(level: int, seed: int) -> Problem:
    rng = random.Random(f"diff-{level}-{seed}")  # string seed: stable across processes
    f = _expression(rng, level)
    ans = sp.diff(f, X)
    return Problem(
        prompt=f"Differentiate with respect to x: {sp.sstr(f)}",
        answer=sp.sstr(ans), kind="differentiate", level=level, _expr=ans,
    )


def make_integrate(level: int, seed: int) -> Problem:
    rng = random.Random(f"int-{level}-{seed}")
    F = _expression(rng, level)          # draw the antiderivative...
    integrand = sp.simplify(sp.diff(F, X))  # ...present its derivative
    if integrand == 0:  # constant F: degenerate, retry deterministically
        return make_integrate(level, seed + 1_000_003)
    return Problem(
        prompt=f"Find an antiderivative of: {sp.sstr(integrand)}",
        answer=sp.sstr(F), kind="integrate", level=level, _expr=integrand,
    )


def _limit_parts(level: int, seed: int):
    rng = random.Random(f"lim-{level}-{seed}")
    a = rng.randint(-3, 3)
    q = _expression(rng, min(level, 2))
    s_ = rng.randint(1, 4) * X + rng.randint(1, 5)
    if s_.subs(X, a) == 0 or q.subs(X, a) is sp.nan:
        return _limit_parts(level, seed + 1_000_003)
    num = sp.expand((X - a) * q)
    den = sp.expand((X - a) * s_)
    ans = sp.simplify(sp.Rational(1, 1) * q.subs(X, a) / s_.subs(X, a))
    return a, q, s_, num, den, ans


def make_limit(level: int, seed: int) -> Problem:
    a, q, s_, num, den, ans = _limit_parts(level, seed)
    return Problem(
        prompt=f"Evaluate the limit as x approaches {a} of ({sp.sstr(num)}) / ({sp.sstr(den)})",
        answer=sp.sstr(ans), kind="limit", level=level, _expr=ans,
    )


def make_limit_traced(level: int, seed: int) -> Problem:
    """Same limits, but the target is the worked factor/cancel/substitute
    trace ending in 'Answer: <value>' — the generator knows its own
    construction, so correct step decompositions are free. check() scores
    only the final answer line (the steps are scaffolding, the metric
    stays symbolic)."""
    a, q, s_, num, den, ans = _limit_parts(level, seed)
    trace = "\n".join([
        f"Step 1: factor the numerator: {sp.sstr(num)} = (x - ({a}))*({sp.sstr(q)})",
        f"Step 2: factor the denominator: {sp.sstr(den)} = (x - ({a}))*({sp.sstr(s_)})",
        f"Step 3: cancel the common factor (x - ({a})): "
        f"the limit equals ({sp.sstr(q)})/({sp.sstr(s_)}) at x = {a}",
        f"Step 4: substitute x = {a}: ({sp.sstr(q.subs(X, a))})/({sp.sstr(s_.subs(X, a))})",
        f"Answer: {sp.sstr(ans)}",
    ])
    return Problem(
        prompt=(f"Evaluate the limit as x approaches {a} of "
                f"({sp.sstr(num)}) / ({sp.sstr(den)}). Work step by step, "
                "then give the final line as 'Answer: <value>'."),
        answer=trace, kind="limit_traced", level=level, _expr=ans,
    )


def make_second_derivative(level: int, seed: int) -> Problem:
    rng = random.Random(f"diff2-{level}-{seed}")
    f = _expression(rng, level)
    ans = sp.diff(f, X, 2)
    return Problem(
        prompt=f"Find the second derivative with respect to x of: {sp.sstr(f)}",
        answer=sp.sstr(ans), kind="second_derivative", level=level, _expr=ans,
    )


def make_definite_integral(level: int, seed: int) -> Problem:
    """Reverse-constructed like make_integrate; answer F(b) - F(a) is a
    closed-form constant, checked symbolically."""
    rng = random.Random(f"defint-{level}-{seed}")
    F = _expression(rng, min(level, 2))
    if any(f.func == sp.log for f in sp.preorder_traversal(F)):
        return make_definite_integral(level, seed + 1_000_003)  # keep domain safe
    a = rng.randint(0, 2)
    b = a + rng.randint(1, 3)
    integrand = sp.simplify(sp.diff(F, X))
    if integrand == 0:
        return make_definite_integral(level, seed + 1_000_003)
    ans = sp.simplify(F.subs(X, b) - F.subs(X, a))
    return Problem(
        prompt=(f"Evaluate the definite integral of {sp.sstr(integrand)} "
                f"with respect to x from {a} to {b}"),
        answer=sp.sstr(ans), kind="definite_integral", level=level, _expr=ans,
    )


def make_tangent_line(level: int, seed: int) -> Problem:
    """Tangent line to f at x = a; answer is a linear expression in x."""
    rng = random.Random(f"tan-{level}-{seed}")
    f = _expression(rng, min(level, 2))
    if any(fn.func == sp.log for fn in sp.preorder_traversal(f)):
        return make_tangent_line(level, seed + 1_000_003)
    a = rng.randint(-2, 2)
    slope = sp.diff(f, X).subs(X, a)
    ans = sp.expand(f.subs(X, a) + slope * (X - a))
    return Problem(
        prompt=(f"Find the tangent line to f(x) = {sp.sstr(f)} at x = {a}. "
                "Give the line as an expression in x."),
        answer=sp.sstr(ans), kind="tangent_line", level=level, _expr=ans,
    )


_MAKERS = {
    "differentiate": make_differentiate,
    "integrate": make_integrate,
    "limit": make_limit,
    "limit_traced": make_limit_traced,
    "second_derivative": make_second_derivative,
    "cdiff": make_cdiff,
    "cint": make_cint,
    "dsum": make_sum,
    "drec": make_recurrence,
    "taylor": make_taylor,
    "continuity": make_continuity,
    "definite_integral": make_definite_integral,
    "tangent_line": make_tangent_line,
}

ALL_KINDS = tuple(_MAKERS)


def _resolve_maker(kind: str):
    """Makers from sibling modules (linalg, odes) register lazily — avoids
    an import cycle since they build on Problem from this module."""
    if kind not in _MAKERS:
        from llmopt.mathgen import (linalg, mechanics, multivar, ntheory,
                                    odes, proofs)

        _MAKERS.update(linalg.MAKERS)
        _MAKERS.update(odes.MAKERS)
        _MAKERS.update(ntheory.MAKERS)
        _MAKERS.update(multivar.MAKERS)
        _MAKERS.update(mechanics.MAKERS)
        _MAKERS.update(proofs.MAKERS)
    return _MAKERS[kind]


class DatasetExhausted(RuntimeError):
    """make_dataset could not find a fresh prompt within its rejection
    budget: every cell it cycles through is exhausted (or excluded).

    Carries the sampling state at the moment of failure so the
    exhausted cell is diagnosable without re-running: the requested
    ``n``, how many rows were ``produced`` (also available as
    ``partial``), the ``seed``, the number of maker ``attempts`` made,
    the ``exclude_size``, the cells (kind, level) cycled, per-cell
    attempt and reject counts, and the rejection cap that fired.
    """

    def __init__(self, *, n, produced, seed, attempts, exclude_size, cells,
                 attempts_by_cell, rejects_by_cell, consecutive_rejects,
                 max_consecutive_rejects, partial):
        self.n = n
        self.produced = produced
        self.seed = seed
        self.attempts = attempts
        self.exclude_size = exclude_size
        self.cells = tuple(cells)
        self.attempts_by_cell = dict(attempts_by_cell)
        self.rejects_by_cell = dict(rejects_by_cell)
        self.consecutive_rejects = consecutive_rejects
        self.max_consecutive_rejects = max_consecutive_rejects
        self.partial = list(partial)
        per_cell = ", ".join(
            f"{kind} level {level}: {self.rejects_by_cell[(kind, level)]}"
            f"/{self.attempts_by_cell[(kind, level)]} rejected"
            for kind, level in self.cells)
        super().__init__(
            f"make_dataset exhausted: {consecutive_rejects} consecutive "
            f"duplicate-or-excluded prompts (cap {max_consecutive_rejects}) "
            f"after {attempts} attempts; produced {produced} of n={n}, "
            f"seed={seed}, exclude={exclude_size}; cells [{per_cell}]")


def _default_rejection_cap(n_cells: int) -> int:
    """Rejections in a row that mean the cycled cells are exhausted.

    make_dataset cycles kinds x levels, so one full cycle touches every
    cell once; 100 full cycles with no fresh prompt is exhaustion. The
    margin is wide against legitimate near-saturation: the 9000-row
    integrate-only training shape (train_calculus, 300 excluded)
    measured 6548 rejects in 15548 attempts with a longest run of 11
    (2026-10-16), and the default three-kind three-level shape at
    n=200 measured a longest run of 1.
    """
    return 100 * n_cells


def make_dataset(
    n: int, *, kinds=("differentiate", "integrate", "limit"),
    levels=(1, 2, 3), seed: int = 0, exclude: frozenset[str] = frozenset(),
    max_consecutive_rejects: int | None = None, wall: float | None = None,
) -> list[Problem]:
    """n unique problems cycling kinds x levels, deterministic per seed.

    Prompts are deduplicated, and any prompt in ``exclude`` is skipped —
    generate the eval set first, then pass its prompts here so the train
    set provably contains no eval problem (random seeds alone don't
    guarantee it: the low-difficulty space is small enough to collide).

    Item ``i`` (counting rejected attempts) draws seed
    ``seed * 1_000_000 + i``; this mapping and the makers' own
    ``seed + 1_000_003`` retries are frozen, so every historical dataset
    reproduces byte-for-byte (pinned in tests/fixtures/mathgen_pins.json).

    Generation is bounded: when ``max_consecutive_rejects`` attempts in
    a row (default ``100 * len(kinds) * len(levels)``) yield only
    duplicate or excluded prompts, ``DatasetExhausted`` is raised with
    the sampling diagnostics. Nothing is returned partially; the rows
    produced so far ride on the exception as ``partial``.

    ``wall`` (seconds, default None) runs every maker call in one
    reusable CPU-only subprocess (``llmopt.mathgen.isolated``); a maker
    that exceeds the wall raises ``MakerTimeout`` and a dead worker
    raises ``MakerCrashed`` — the item is never skipped or replaced.
    Output is identical to the in-process path.
    """
    if not isinstance(n, int) or isinstance(n, bool) or n < 0:
        raise ValueError(f"n must be a non-negative int, got {n!r}")
    kinds = tuple(kinds)
    levels = tuple(levels)
    if not kinds:
        raise ValueError("kinds must name at least one problem kind")
    if not levels:
        raise ValueError("levels must contain at least one level")
    for kind in kinds:
        if ":" not in kind:
            _resolve_maker(kind)  # KeyError before any generation
    cells = tuple((kind, level) for level in levels for kind in kinds)
    if max_consecutive_rejects is None:
        max_consecutive_rejects = _default_rejection_cap(len(cells))
    if not isinstance(max_consecutive_rejects, int) or max_consecutive_rejects < 1:
        raise ValueError("max_consecutive_rejects must be a positive int, "
                         f"got {max_consecutive_rejects!r}")
    if wall is None:
        makers = {kind: _resolve_maker(kind) for kind in kinds}
        return _fill(n, kinds, levels, seed, exclude, max_consecutive_rejects,
                     cells, makers)
    from llmopt.mathgen.isolated import MakerWorker
    with MakerWorker(wall=wall) as worker:
        makers = {kind: (lambda level, s, _k=kind: worker.make(_k, level, s))
                  for kind in kinds}
        return _fill(n, kinds, levels, seed, exclude, max_consecutive_rejects,
                     cells, makers)


def _fill(n, kinds, levels, seed, exclude, max_consecutive_rejects, cells,
          makers) -> list[Problem]:
    out = []
    seen = set(exclude)
    attempts_by_cell = dict.fromkeys(cells, 0)
    rejects_by_cell = dict.fromkeys(cells, 0)
    run = 0
    i = 0
    while len(out) < n:
        kind = kinds[i % len(kinds)]
        level = levels[(i // len(kinds)) % len(levels)]
        p = makers[kind](level, seed * 1_000_000 + i)
        i += 1
        attempts_by_cell[(kind, level)] += 1
        if p.prompt in seen:
            rejects_by_cell[(kind, level)] += 1
            run += 1
            if run >= max_consecutive_rejects:
                raise DatasetExhausted(
                    n=n, produced=len(out), seed=seed, attempts=i,
                    exclude_size=len(exclude), cells=cells,
                    attempts_by_cell=attempts_by_cell,
                    rejects_by_cell=rejects_by_cell,
                    consecutive_rejects=run,
                    max_consecutive_rejects=max_consecutive_rejects,
                    partial=out)
            continue
        run = 0
        seen.add(p.prompt)
        out.append(p)
    return out


def make_split(
    n_train: int, n_eval: int, *, kinds=("differentiate", "integrate", "limit"),
    levels=(1, 2, 3), train_seed: int = 0, eval_seed: int = 99,
    max_consecutive_rejects: int | None = None, wall: float | None = None,
) -> tuple[list[Problem], list[Problem]]:
    """(train, eval) with prompt disjointness enforced, not assumed.

    Builds the eval set first with ``eval_seed`` and passes its prompts
    as ``exclude`` to the train draw with ``train_seed``: the train set
    provably contains no eval prompt whatever the cell cardinality.
    Distinct seeds alone do not separate the halves — a maker's
    ``seed + 1_000_003`` retry lands in the next seed band, and cells
    such as drec level 1 (24 prompts) or taylor level 1 (15) collide
    within a handful of draws. The eval set equals
    ``make_dataset(n_eval, ..., seed=eval_seed)`` exactly, so an existing
    eval set keeps its identity when a caller migrates to this helper.
    """
    if train_seed == eval_seed:
        raise ValueError("train_seed and eval_seed must differ (they select "
                         "disjoint seed bands; disjointness itself comes "
                         "from exclude=)")
    ev = make_dataset(n_eval, kinds=kinds, levels=levels, seed=eval_seed,
                      max_consecutive_rejects=max_consecutive_rejects, wall=wall)
    train = make_dataset(n_train, kinds=kinds, levels=levels, seed=train_seed,
                         exclude=frozenset(p.prompt for p in ev),
                         max_consecutive_rejects=max_consecutive_rejects,
                         wall=wall)
    return train, ev
